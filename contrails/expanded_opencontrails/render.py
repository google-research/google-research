# coding=utf-8
# Copyright 2026 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Rendering library for Expanded OpenContrails geostationary and Landsat imagery.

This module provides functions to load Level-1 geostationary satellite files
(MTG FCI, GOES-R ABI, or Himawari-8/9 AHI), resample them to a target pyresample
AreaDefinition, and render false color RGB images for contrail detection:
- ash_rgb: Ash RGB scheme on raw brightness temperatures.
- mtg_ash_rgb: Ash scheme on SBAF-adjusted brightness temperatures matching
  GOES-R ABI (MTG only).
- daytime_ash_rgb: Reflectance-based Ash-like RGB from NIR and visible channels
  (MTG and GOES).
- mtg_ash_daytime_blend_rgb / ash_daytime_blend_rgb: Day/night solar zenith
  angle blended composite (MTG and GOES).

For Landsat-collocated Expanded OpenContrails samples
(``goes16_abi_landsat_colocated`` and ``himawari8_ahi_landsat_colocated``), it
also provides:
- ``render_landsat_false_color``: Renders the Landsat-8 contrail false-color
  RGB composite from Level-1 GeoTIFF bands (B9 cirrus, B10 10.9 um, B11 12.0 um)
  and ``MTL.txt`` radiometric calibration metadata.
- ``landsat_boundary_pixel_coords``: Projects Landsat footprint corner
  coordinates onto a geostationary sample's ``AreaDefinition`` pixel grid.

References:
- Contrail Ash RGB: Kulik (2019) MIT thesis
  https://dspace.mit.edu/handle/1721.1/124179
- SBAF: Piontek et al. (2023) https://www.mdpi.com/2072-4292/15/5/1247
"""

from __future__ import annotations

import datetime
import logging
import os
import threading
from typing import Mapping, Sequence

import hdf5plugin

os.environ["HDF5_PLUGIN_PATH"] = hdf5plugin.PLUGIN_PATH

import dask
import numpy as np
from PIL import Image
from pyresample.geometry import AreaDefinition
import satpy.enhancements.enhancer
from satpy.scene import Scene
import skimage.exposure

from contrails import expanded_opencontrails
from contrails.expanded_opencontrails import expanded_opencontrails_io

_LOGGER = logging.getLogger(__name__)
_SATPY_SCENE_LOGGER = logging.getLogger("satpy.scene")

# Landsat-8 contrail false-color normalization bounds:
# - Red: -(T_B10 - T_B11) = T_B11 - T_B10 in [-5.5, 1.0] K (linear)
# - Green: 1 - R_B9 (1.375 um cirrus reflectance) in [0.8, 1.0] + CLAHE
# - Blue: T_B11 in [283, 303] K (daytime) or [243, 303] K (nighttime) + CLAHE
_LANDSAT_TDIFF_BOUNDS: tuple[float, float] = (-5.5, 1.0)
_LANDSAT_CIRRUS_BOUNDS: tuple[float, float] = (0.8, 1.0)
_LANDSAT_T12_DAY_BOUNDS: tuple[float, float] = (283.0, 303.0)
_LANDSAT_T12_NIGHT_BOUNDS: tuple[float, float] = (243.0, 303.0)
_LANDSAT_CLAHE_CLIP_LIMIT: float = 0.03
# Upper bound on Landsat Level-1 GeoTIFF pixel count: accommodates full-scene
# 30 m bands (~60-70M px) and 15 m panchromatic bands (~240M px) while keeping
# Pillow's decompression-bomb protection active for malformed files.
_MAX_LANDSAT_IMAGE_PIXELS: int = 250_000_000
_PIL_MAX_PIXELS_LOCK = threading.Lock()


class _DeferResamplingWarningFilter(logging.Filter):
  """Suppresses Satpy's expected mixed-resolution deferral warning during load.

  Satpy emits ``The following datasets were not created and may require
  resampling to be generated`` whenever ``Scene.load(..., generate=True)``
  encounters a multi-resolution composite (such as ``daytime_ash_rgb`` or
  ``ash_daytime_blend_rgb``) whose inputs are on different native grids. We
  intentionally keep ``generate=True`` so single-band modifiers (3x3 Laplacian
  sharpening) and native-grid SBAF compositors execute at native sensor
  resolution before ``Scene.resample(...)``. This filter is attached only around
  ``Scene.load`` so any composite that still fails after resampling logs
  normally and raises ``KeyError``.
  """

  def filter(self, record):
    return "may require resampling to be generated" not in record.getMessage()


def _warn_if_nighttime_daytime_ash(
    scene,
    area_def,
    color_schemes,
):
  """Logs a clear warning when daytime_ash_rgb is requested on a night scene."""
  if "daytime_ash_rgb" not in color_schemes:
    return
  start_time = scene.start_time
  if start_time is None:
    return
  if start_time.tzinfo is None:
    start_time_utc = start_time.replace(tzinfo=datetime.timezone.utc)
  else:
    start_time_utc = start_time.astimezone(datetime.timezone.utc)

  min_sza_deg, max_sza_deg = expanded_opencontrails_io.solar_zenith_angle_range(
      area_def, start_time_utc
  )
  if min_sza_deg >= expanded_opencontrails_io.DAYTIME_SZA_THRESHOLD_DEG:
    _LOGGER.warning(
        "Requested 'daytime_ash_rgb' on a nighttime scene (solar zenith angle "
        "%.1f–%.1f deg >= %.1f deg). Solar reflectances are zero at night, so "
        "the inverted 'daytime_ash_rgb' output will appear blank white; use "
        "recommended_color_schemes() or thermal IR schemes ('ash_rgb' / "
        "'mtg_ash_rgb') for nighttime imagery.",
        min_sza_deg,
        max_sza_deg,
        expanded_opencontrails_io.DAYTIME_SZA_THRESHOLD_DEG,
    )


def render_color_schemes(
    filenames,
    area_def,
    color_schemes,
    reader,
):
  """Renders contrail false color schemes from satellite Level-1 files.

  Pipeline:
  1. Register contrails.expanded_opencontrails composite and enhancement
     configurations.
  2. Load requested color schemes using the specified Satpy reader, running
     single-band native-grid modifiers and SBAF at native sensor resolution.
  3. Resample onto target area definition using gradient search and generate
     any deferred multi-resolution RGB composites.
  4. Enhance images and extract normalized float arrays of shape (H, W, 3) in
     [0, 1].

  Args:
      filenames: Paths to Level-1 NetCDF or HSD files.
      area_def: Target pyresample AreaDefinition.
      color_schemes: List of color scheme names to render, e.g. ['ash_rgb',
        'mtg_ash_rgb', 'daytime_ash_rgb', 'mtg_ash_daytime_blend_rgb'] for MTG,
        ['ash_rgb', 'daytime_ash_rgb', 'ash_daytime_blend_rgb'] for GOES, or
        ['ash_rgb'] for Himawari.
      reader: Satpy reader name ('fci_l1c_nc' | 'abi_l1b' | 'ahi_hsd').

  Returns:
      Dictionary mapping each color scheme name to a numpy.ndarray of shape
      (H, W, 3) with float values in [0, 1].
  """
  expanded_opencontrails.register()

  # netCDF4 with libh5fcidecomp is not thread-safe; concurrent chunk
  # decompression under Dask's default threaded scheduler causes
  # Segmentation fault (SIGSEGV / exit code 139). Use synchronous scheduler.
  with dask.config.set(scheduler="synchronous"):
    scene = Scene(filenames=list(filenames), reader=reader)
    _warn_if_nighttime_daytime_ash(scene, area_def, color_schemes)

    # Load scene with generate=True so single-band modifiers (native-grid
    # Laplacian sharpening) and SBAF run before spatial resampling. Suppress
    # only Satpy's expected deferral warning for multi-resolution composites
    # that are completed by scene.resample(...) immediately below.
    defer_filter = _DeferResamplingWarningFilter()
    _SATPY_SCENE_LOGGER.addFilter(defer_filter)
    try:
      scene.load(list(color_schemes))
    finally:
      _SATPY_SCENE_LOGGER.removeFilter(defer_filter)

    # Resample onto target area grid directly; reduce_data=True slices natively.
    resampled_scene = scene.resample(area_def, resampler="gradient_search")

    # Enhance and format output RGB arrays
    rendered_schemes: dict[str, np.ndarray] = {}
    for scheme in color_schemes:
      enhanced_image = satpy.enhancements.enhancer.get_enhanced_image(
          resampled_scene[scheme]
      )
      rgb_data = (
          enhanced_image.data.clip(0.0, 1.0).transpose("y", "x", "bands").values
      )
      rendered_schemes[scheme] = rgb_data

  return rendered_schemes


# ==============================================================================
# Landsat-8 Contrail False Color Rendering & Footprint Projection
# ==============================================================================
#
# Landsat scenes are calibrated and rendered directly with Pillow, NumPy, and
# scikit-image rather than through Satpy's built-in `oli_tirs_l1_tif` reader
# for three reasons:
#   1. Collection 1 vs. Collection 2 metadata: the anonymous public GCS mirror
#      (`gs://gcp-public-data-landsat`) hosts Landsat Collection 1 scenes with
#      ODL `*_MTL.txt` metadata and no `*_MTL.xml`, whereas Satpy's
#      `oli_tirs_l1_tif` reader requires Collection 2 `*_MTL.xml` files and
#      Collection 2 XML group names.
#   2. Local CLAHE enhancement: Satpy/trollimage only offers global histogram
#      equalization, so adaptive contrast enhancement (`equalize_adapthist`) on
#      the cirrus and 12 um channels still requires scikit-image.
#   3. Dependencies and efficiency: decoding the tiled LZW-compressed 16-bit
#      GeoTIFFs directly with Pillow and box-averaging before calibration avoids
#      pulling in GDAL/rasterio/rioxarray/defusedxml/geotiepoints/bottleneck
#      and avoids calibrating ~62M full-resolution 30 m pixels before
#      downsampling.


def _read_and_downsample_landsat_band(
    path,
    downsample_factor,
):
  """Reads a Landsat GeoTIFF band, box-averages valid pixels, and masks 0s."""
  # Temporarily raise Pillow's pixel limit to a finite Landsat-sized upper bound
  # under a lock so full-scene GeoTIFFs decode without warnings while retaining
  # decompression-bomb protection and thread safety.
  with _PIL_MAX_PIXELS_LOCK:
    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = _MAX_LANDSAT_IMAGE_PIXELS
    try:
      with Image.open(path) as image:
        raw_counts = np.asarray(image)
    finally:
      Image.MAX_IMAGE_PIXELS = previous_max_pixels
  if raw_counts.ndim != 2:
    raise ValueError(
        f"Expected 2D Landsat band raster in {os.fspath(path)}, got shape "
        f"{raw_counts.shape}."
    )
  if downsample_factor > 1:
    out_height = raw_counts.shape[0] // downsample_factor
    out_width = raw_counts.shape[1] // downsample_factor
    if out_height == 0 or out_width == 0:
      raise ValueError(
          f"downsample_factor={downsample_factor} exceeds raster dimensions "
          f"{raw_counts.shape} for {os.fspath(path)}."
      )
    trimmed = raw_counts[
        : out_height * downsample_factor, : out_width * downsample_factor
    ]
    blocks = trimmed.reshape(
        out_height, downsample_factor, out_width, downsample_factor
    )
    # Landsat Level-1 GeoTIFFs use 0 for pixels outside the tilted sensor swath.
    # Average only non-zero pixels per block so partial blocks along the swath
    # edge are not diluted toward 0 before radiometric calibration. Because
    # nodata elements are already 0, blocks.sum equals the valid-pixel sum
    # without allocating a second full-resolution array.
    valid_counts = (blocks != 0).sum(axis=(1, 3))
    valid_sums = blocks.sum(axis=(1, 3), dtype=np.float64)
    downsampled = np.full((out_height, out_width), np.nan, dtype=np.float64)
    return np.divide(
        valid_sums, valid_counts, out=downsampled, where=valid_counts > 0
    )

  # Landsat Level-1 GeoTIFFs use 0 for pixels outside the tilted sensor swath.
  return np.where(raw_counts == 0, np.nan, raw_counts.astype(np.float64))


def _require_mtl_float(metadata, key):
  """Extracts a required floating-point calibration constant from MTL metadata."""
  if key not in metadata:
    raise KeyError(f"Missing required Landsat MTL metadata key: {key!r}")
  return float(metadata[key])


def _landsat_brightness_temperature(
    counts,
    metadata,
    band_number,
):
  """Converts Landsat TIRS quantized counts to TOA brightness temperature (K)."""
  rad_mult = _require_mtl_float(metadata, f"RADIANCE_MULT_BAND_{band_number}")
  rad_add = _require_mtl_float(metadata, f"RADIANCE_ADD_BAND_{band_number}")
  k1_constant = _require_mtl_float(metadata, f"K1_CONSTANT_BAND_{band_number}")
  k2_constant = _require_mtl_float(metadata, f"K2_CONSTANT_BAND_{band_number}")
  # USGS Level-1 radiance rescaling and inverted Planck formula:
  # T = K2 / ln(K1 / L + 1).
  radiance = counts * rad_mult + rad_add
  return k2_constant / np.log((k1_constant / radiance) + 1.0)


def _landsat_toa_reflectance(
    counts,
    metadata,
    band_number,
):
  """Converts Landsat OLI quantized counts to TOA planetary reflectance."""
  refl_mult = _require_mtl_float(
      metadata, f"REFLECTANCE_MULT_BAND_{band_number}"
  )
  refl_add = _require_mtl_float(metadata, f"REFLECTANCE_ADD_BAND_{band_number}")
  return counts * refl_mult + refl_add


def _normalize_landsat_channel(
    signal,
    bounds,
    adapt,
):
  """Linearly normalizes a Landsat channel to [0, 1] with optional CLAHE."""
  lower, upper = bounds
  normalized = np.clip((signal - lower) / (upper - lower), 0.0, 1.0)
  if adapt and not (
      np.all(np.isnan(normalized) | np.isclose(normalized, 0.0, atol=1e-3))
      or np.all(np.isnan(normalized) | np.isclose(normalized, 1.0, atol=1e-3))
  ):
    # Replace nodata NaNs with 0 before CLAHE so scikit-image's uint16
    # conversion does not emit invalid-cast RuntimeWarnings.
    finite_channel = np.where(np.isfinite(normalized), normalized, 0.0)
    normalized = skimage.exposure.equalize_adapthist(
        finite_channel, clip_limit=_LANDSAT_CLAHE_CLIP_LIMIT
    )
  return normalized


def render_landsat_false_color(
    mtl_path,
    band_paths,
    downsample_factor = 10,
    night = False,
):
  """Renders the Landsat-8 contrail false-color RGB composite.

  Matches the Landsat false-color visualization shown alongside geostationary
  imagery during Expanded OpenContrails labeling:
  - **Red**: ``-(T_B10 - T_B11)`` in ``[-5.5, 1.0]`` K (linear stretch).
  - **Green**: ``1 - R_B9`` (1.375 um cirrus reflectance) in ``[0.8, 1.0]``
    with adaptive histogram equalization (CLAHE, ``clip_limit=0.03``); zeros
    when ``night=True``.
  - **Blue**: ``T_B11`` in ``[283, 303]`` K (daytime) or ``[243, 303]`` K
    (nighttime) with CLAHE (``clip_limit=0.03``).

  Pixels outside the tilted Landsat swath (nodata ``0`` in thermal bands) are
  rendered as black ``(0, 0, 0)``.

  Args:
      mtl_path: Local path to the scene's ``*_MTL.txt`` metadata file.
      band_paths: Mapping from band name (``'B10'``, ``'B11'``, and ``'B9'``
        when ``night=False``) to local GeoTIFF paths.
      downsample_factor: Positive integer spatial box-averaging factor (default
        ``10``, reducing ~7700x7700 30 m scenes to ~770x770).
      night: If True, omits Band 9 cirrus reflectance and widens the Band 11
        temperature range for nighttime scenes.

  Returns:
      Float64 RGB array of shape ``(H, W, 3)`` with values in ``[0, 1]``.

  Raises:
      ValueError: If ``downsample_factor < 1`` or band raster shapes disagree.
      KeyError: If required bands or MTL calibration keys are missing.
  """
  if downsample_factor < 1:
    raise ValueError(
        f"downsample_factor must be >= 1, got {downsample_factor}."
    )
  required_bands = ("B10", "B11") if night else ("B9", "B10", "B11")
  for required_band in required_bands:
    if required_band not in band_paths:
      raise KeyError(
          f"Missing required Landsat band {required_band!r} in band_paths "
          f"(got {sorted(band_paths)})."
      )

  metadata = expanded_opencontrails_io.parse_landsat_mtl(mtl_path)

  # Read, downsample, and radiometrically calibrate thermal bands B10 and B11.
  counts_b10 = _read_and_downsample_landsat_band(
      band_paths["B10"], downsample_factor
  )
  counts_b11 = _read_and_downsample_landsat_band(
      band_paths["B11"], downsample_factor
  )
  if counts_b10.shape != counts_b11.shape:
    raise ValueError(
        f"Landsat B10 shape {counts_b10.shape} does not match B11 shape "
        f"{counts_b11.shape}."
    )
  bt_10 = _landsat_brightness_temperature(counts_b10, metadata, band_number=10)
  bt_11 = _landsat_brightness_temperature(counts_b11, metadata, band_number=11)

  # Compute R (B11 - B10), G (inverted cirrus reflectance), and B (B11).
  red = _normalize_landsat_channel(
      -(bt_10 - bt_11), _LANDSAT_TDIFF_BOUNDS, adapt=False
  )
  if night:
    green = np.zeros_like(bt_11)
    t12_bounds = _LANDSAT_T12_NIGHT_BOUNDS
  else:
    counts_b9 = _read_and_downsample_landsat_band(
        band_paths["B9"], downsample_factor
    )
    if counts_b9.shape != counts_b11.shape:
      raise ValueError(
          f"Landsat B9 shape {counts_b9.shape} does not match B11 shape "
          f"{counts_b11.shape}."
      )
    cirrus_reflectance = _landsat_toa_reflectance(
        counts_b9, metadata, band_number=9
    )
    green = _normalize_landsat_channel(
        1.0 - cirrus_reflectance, _LANDSAT_CIRRUS_BOUNDS, adapt=True
    )
    t12_bounds = _LANDSAT_T12_DAY_BOUNDS
  blue = _normalize_landsat_channel(bt_11, t12_bounds, adapt=True)

  # Stack channels and zero out pixels outside the valid swath border.
  rgb = np.stack([red, green, blue], axis=-1)
  valid_swath = np.isfinite(bt_10) & np.isfinite(bt_11)
  rgb = np.where(valid_swath[Ellipsis, np.newaxis], np.nan_to_num(rgb, nan=0.0), 0.0)
  return np.clip(rgb, 0.0, 1.0)


def landsat_boundary_pixel_coords(
    area_def,
    boundary_lats,
    boundary_lngs,
):
  """Projects Landsat footprint boundary lat/lng corners to pixel coordinates.

  Args:
      area_def: Target geostationary sample ``AreaDefinition``.
      boundary_lats: 1D array of polygon vertex latitudes (degrees north).
      boundary_lngs: 1D array of polygon vertex longitudes (degrees east).

  Returns:
      Float64 array of shape ``(N, 2)`` containing ``(col, row)`` pixel
      coordinates suitable for ``matplotlib.patches.Polygon``.

  Raises:
      ValueError: If coordinate arrays are not matching 1D arrays with at least
        3 vertices or if projection yields non-finite coordinates.
  """
  lats = np.asarray(boundary_lats, dtype=np.float64)
  lngs = np.asarray(boundary_lngs, dtype=np.float64)
  if lats.ndim != 1 or lats.shape != lngs.shape or lats.size < 3:
    raise ValueError(
        "boundary_lats and boundary_lngs must be matching 1D arrays with at "
        f"least 3 vertices; got shapes {lats.shape} and {lngs.shape}."
    )
  cols, rows = area_def.get_array_coordinates_from_lonlat(lngs, lats)
  coords = np.column_stack([cols, rows]).astype(np.float64)
  if not np.all(np.isfinite(coords)):
    raise ValueError(
        "Landsat boundary coordinates failed to project onto"
        f" {area_def.area_id!r}."
    )
  return coords
