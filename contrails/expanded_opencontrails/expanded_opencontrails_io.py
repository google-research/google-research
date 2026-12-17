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

"""Expanded OpenContrails sample loader and satellite L1b/L1c access utilities.

Provides pure third-party I/O helpers for an open-source Satpy notebook:
1. ``read_expanded_opencontrails_sample`` and
   ``fetch_expanded_opencontrails_sample``: Downloads release NetCDF files
   anonymously from ``gs://expanded_opencontrails_dataset`` and reads them into
   an ``ExpandedOpenContrailsSample`` dataclass containing the UTM
   ``AreaDefinition``, UTC ``scan_start_time``, satellite name,
   ``contrail_mask``, and optional per-labeler and Landsat collocation fields.
2. ``fetch_goes_l1b``: Fetches GOES-R ABI Level-1b Full Disk (``ABI-L1b-RadF``)
   channel NetCDF files anonymously from public Google Cloud Storage buckets
   using ``gcsfs``.
3. ``find_local_fci_l1c``: Locates local MTG FCI Level-1c FDHSI and HRFI
   ``CHK-BODY`` NetCDF chunks matching a repeat-cycle start time.
4. ``download_fci_l1c_eumdac``: Searches EUMETSAT Data Store via ``eumdac`` for
   FDHSI (``EO:EUM:DAT:0662``) and HRFI (``EO:EUM:DAT:0665``) products and
   downloads only the ``CHK-BODY`` chunks overlapping a target
   ``AreaDefinition``.
5. ``fetch_himawari_hsd``: Fetches Himawari-8/9 AHI Level-1b Full Disk
   (``AHI-L1b-FLDK``) HSD segments anonymously from public NOAA Google Cloud
   Storage buckets using ``gcsfs`` and decompresses ``.DAT.bz2`` segments
   atomically to ``.DAT``.
6. ``fetch_landsat_l1`` and ``parse_landsat_mtl``: Fetches Landsat-8 Level-1
   GeoTIFF bands and ``MTL.txt`` metadata anonymously from Google Cloud's public
   Landsat bucket (``gs://gcp-public-data-landsat``) for Landsat-collocated
   Expanded OpenContrails samples.
"""

from __future__ import annotations

import bz2
import dataclasses
import datetime
import glob
import math
import os
import re
import shutil
import tempfile
from typing import Sequence

import numpy as np
from pyorbital import astronomy
from pyresample.area_config import create_area_def
from pyresample.area_config import load_area_from_string
from pyresample.geometry import AreaDefinition
import xarray as xr

# ==============================================================================
# Platform Mappings & Filename Patterns
# ==============================================================================

KNOWN_SATELLITES: frozenset[str] = frozenset({
    "GOES-16 ABI",
    "GOES-17 ABI",
    "GOES-18 ABI",
    "GOES-19 ABI",
    "Meteosat-12 FCI",
    "Himawari AHI",
    "Himawari-8 AHI",
    "Himawari-9 AHI",
})

# GOES-R ABI thermal infrared channels for ash_rgb (also sufficient for
# nighttime scenes where solar channels have no signal).
GOES_ASH_CHANNELS: tuple[str, ...] = ("C11", "C14", "C15")

# Standard GOES-R ABI channels for ash_rgb, daytime_ash_rgb, and blend schemes.
GOES_ASH_DAYTIME_CHANNELS: tuple[str, ...] = (
    "C02",
    "C04",
    "C06",
    "C11",
    "C14",
    "C15",
)

# Solar zenith angle (degrees) at or above which sunz_corrected_uncapped masks
# solar reflectances to zero and DayNightCompositor weights the nighttime Ash
# scheme at 1.0.
DAYTIME_SZA_THRESHOLD_DEG: float = 90.0

# Maps the Expanded OpenContrails `satellite` global attribute to
# (public GCS bucket name, ABI filename platform code).
GOES_PLATFORM_BUCKETS: dict[str, tuple[str, str]] = {
    "GOES-16 ABI": ("gcp-public-data-goes-16", "G16"),
    "GOES-17 ABI": ("gcp-public-data-goes-17", "G17"),
    "GOES-18 ABI": ("gcp-public-data-goes-18", "G18"),
    "GOES-19 ABI": ("gcp-public-data-goes-19", "G19"),
}

# Himawari-8/9 AHI thermal IR channels used for ash_rgb.
HIMAWARI_ASH_CHANNELS: tuple[str, ...] = ("B11", "B14", "B15")

# Maps explicit Himawari platform names to (public GCS bucket name, HSD code).
HIMAWARI_PLATFORM_BUCKETS: dict[str, tuple[str, str]] = {
    "Himawari-8 AHI": ("noaa-himawari8", "H08"),
    "Himawari-9 AHI": ("noaa-himawari9", "H09"),
}

# Operational handover from Himawari-8 to Himawari-9 (2022-12-13 05:00 UTC).
_HIMAWARI_HANDOVER_TIME_UTC = datetime.datetime(
    2022, 12, 13, 5, 0, 0, tzinfo=datetime.timezone.utc
)

# Himawari AHI 2 km Full Disk geostationary geometry (140.7 deg E, 5500x5500).
# Ten equal-height strips S0110 (northernmost) .. S1010 (southernmost).
_HIMAWARI_HALF_DISK_METERS = 5499999.9012
_HIMAWARI_FULL_DISK_SEGMENTS = 10
_HIMAWARI_FULL_DISK_AREA = create_area_def(
    area_id="himawari_ahi_full_disk_2km",
    description="Himawari AHI 2 km Full Disk geostationary reference grid",
    projection={
        "proj": "geos",
        "h": 35785863.0,
        "lon_0": 140.7,
        "a": 6378137.0,
        "b": 6356752.3,
        "sweep": "y",
        "units": "m",
    },
    width=5500,
    height=5500,
    area_extent=(
        -_HIMAWARI_HALF_DISK_METERS,
        -_HIMAWARI_HALF_DISK_METERS,
        _HIMAWARI_HALF_DISK_METERS,
        _HIMAWARI_HALF_DISK_METERS,
    ),
)

# EUMETSAT Data Store collection IDs for MTG FCI Level-1c Normal (FDHSI) and
# High-Resolution (HRFI) Full Disk products.
FCI_FDHSI_COLLECTION_ID = "EO:EUM:DAT:0662"
FCI_HRFI_COLLECTION_ID = "EO:EUM:DAT:0665"

# MTG FCI Full Disk geostationary geometry constants (normalized geostationary
# projection at 0 deg longitude; 11,136 1 km rows in [-5568, +5568] km).
_MTG_HALF_DISK_METERS = 5568000.0
_MTG_FULL_DISK_CHUNKS = 40
_MTG_FULL_DISK_AREA = create_area_def(
    area_id="mtg_fci_full_disk_1km",
    description="MTG FCI 1 km Full Disk geostationary reference grid",
    projection={
        "proj": "geos",
        "h": 35786400.0,
        "lon_0": 0.0,
        "a": 6378137.0,
        "rf": 298.257223563,
        "sweep": "y",
        "units": "m",
    },
    width=11136,
    height=11136,
    area_extent=(
        -_MTG_HALF_DISK_METERS,
        -_MTG_HALF_DISK_METERS,
        _MTG_HALF_DISK_METERS,
        _MTG_HALF_DISK_METERS,
    ),
)

# GOES-R ABI L1b Full Disk filename pattern (Satpy abi_l1b.yaml):
# OR_ABI-L1b-RadF-M{mode}C{ch:02d}_{platform}_s{YYYY}{DDD}{HH}{MM}{SS}{d}_e..._c....nc
_GOES_RADF_FILENAME_RE = re.compile(
    r"^OR_ABI-L1b-RadF-M\d(?P<channel>C\d{2})_(?P<platform>G\d{2})"
    r"_s(?P<start_minute>\d{11})(?P<start_sec_tenths>\d{3})"
    r"_e\d{14}_c\d{14}\.nc$"
)

# Himawari AHI HSD Full Disk filename pattern (Satpy ahi_hsd.yaml):
# HS_{H08|H09}_{YYYYMMDD}_{HHMM}_{Bnn}_FLDK_R{dd}_S{seg}{tot}.DAT(.bz2)?
_HIMAWARI_HSD_FILENAME_RE = re.compile(
    r"^HS_(?P<platform>H0[89])_(?P<scan_date>\d{8})_(?P<scan_time>\d{4})_"
    r"(?P<channel>B\d{2})_FLDK_R\d{2}_"
    r"S(?P<segment>\d{2})(?P<total_segments>\d{2})\.DAT(?:\.bz2)?$"
)

# MTG FCI L1c body-chunk filename pattern (Satpy fci_l1c_nc.yaml):
# W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-{FDHSI|HRFI}-{coverage}--CHK-BODY---NC4E_C_EUMT_{processing_time}_{facility}_{env}_{start_time}_{end_time}_{proc_mode}_{comp}_{disp}_{repeat_cycle}_{chunk}.nc
_FCI_BODY_CHUNK_RE = re.compile(
    r"^W_[A-Za-z0-9-]+,[A-Za-z0-9+]+,MTI\d\+FCI-1C-RRAD-"
    r"(?P<product>FDHSI|HRFI)-(?P<coverage>[A-Za-z0-9]+)-"
    r"[^_]*-BODY-[^_]*_"
    r"[A-Za-z0-9]+_[A-Za-z0-9]+_"
    r"(?P<processing_time>\d{14})_"
    r"[A-Za-z0-9]+_[A-Za-z0-9]+_"
    r"(?P<start_time>\d{14})_(?P<end_time>\d{14})_"
    r"[A-Za-z0-9]*_[A-Za-z0-9]*_[A-Za-z0-9]*_"
    r"(?P<repeat_cycle>\d{4})_(?P<chunk>\d{4})\.nc$"
)

# Public Google Cloud Storage bucket hosting the Expanded OpenContrails dataset.
EXPANDED_OPENCONTRAILS_PUBLIC_BUCKET: str = "expanded_opencontrails_dataset"

# Dataset directory names inside gs://expanded_opencontrails_dataset.
EXPANDED_OPENCONTRAILS_DATASETS: tuple[str, ...] = (
    "goes16_abi_landsat_colocated",
    "goes16_abi_ocean",
    "goes18_abi",
    "himawari8_ahi",
    "himawari8_ahi_landsat_colocated",
    "meteosat12_fci",
)

# Split subdirectories inside each dataset folder.
EXPANDED_OPENCONTRAILS_SPLITS: tuple[str, ...] = (
    "train",
    "validation",
    "test",
)

# Public Google Cloud Storage bucket hosting USGS Landsat Level-1 scenes.
LANDSAT_PUBLIC_BUCKET: str = "gcp-public-data-landsat"

# Landsat-8 bands required for the contrail false-color scheme:
# B9 (1.375 um cirrus reflectance), B10 (10.9 um TIRS), B11 (12.0 um TIRS).
LANDSAT_FALSE_COLOR_BANDS: tuple[str, ...] = ("B9", "B10", "B11")

# USGS Landsat Level-1 product identifier pattern, e.g.:
# LC08_L1TP_044030_20190823_20190903_01_T1
_LANDSAT_SCENE_ID_RE = re.compile(
    r"^(?P<sensor>L[COTEM]\d{2})_(?P<level>L1[A-Z]{2})_"
    r"(?P<path>\d{3})(?P<row>\d{3})_(?P<acq_date>\d{8})_"
    r"(?P<proc_date>\d{8})_(?P<collection>\d{2})_(?P<tier>T[12]|RT)$"
)
_LANDSAT_BAND_SUFFIX_RE = re.compile(
    r"_(?:B(?:[1-9]|1[01])\.TIF|MTL\.txt)$", re.IGNORECASE
)

_FCI_COVERAGE_REPEAT_CYCLE_MINUTES: dict[str, float] = {
    "FD": 10.0,
    "Q4": 2.5,
}


@dataclasses.dataclass(frozen=True)
class ExpandedOpenContrailsSample:
  """Parsed Expanded OpenContrails release NetCDF sample.

  Attributes:
      area_def: Target UTM pyresample AreaDefinition parsed from the global
        ``area_definition`` YAML attribute.
      scan_start_time: Timezone-aware UTC datetime parsed from the global
        ``scan_start_time`` attribute.
      satellite: Satellite platform and sensor string (e.g. ``'GOES-16 ABI'`` or
        ``'Meteosat-12 FCI'``).
      contrail_mask: 2D boolean contrail mask array from the ``contrail_mask``
        variable.
      individual_labeler_masks: Optional 3D boolean array of shape
        ``(num_labelers, H, W)`` from ``individual_labeler_masks``.
      individual_labeler_instance_masks: Optional 4D boolean array of shape
        ``(num_labelers, max_contrails, H, W)`` from
        ``individual_labeler_instance_masks``.
      num_contrails_per_labeler: Optional 1D int32 array of shape
        ``(num_labelers,)`` from ``num_contrails_per_labeler``.
      landsat_filename: Optional Landsat-8 Level-1 band filename (e.g.
        ``'LC08_L1TP_..._01_T1_B10.TIF'``) present on Landsat-collocated samples
        (``goes16_abi_landsat_colocated``, ``himawari8_ahi_landsat_colocated``).
      landsat_mask: Optional 2D boolean mask indicating pixels inside the
        collocated Landsat footprint on the geostationary label grid.
      landsat_boundary_lats: Optional 1D float64 array of Landsat footprint
        corner latitudes (degrees north) translated to the geostationary scan.
      landsat_boundary_lngs: Optional 1D float64 array of Landsat footprint
        corner longitudes (degrees east) translated to the geostationary scan.
  """

  area_def: AreaDefinition
  scan_start_time: datetime.datetime
  satellite: str
  contrail_mask: np.ndarray
  individual_labeler_masks: np.ndarray | None = None
  individual_labeler_instance_masks: np.ndarray | None = None
  num_contrails_per_labeler: np.ndarray | None = None
  landsat_filename: str | None = None
  landsat_mask: np.ndarray | None = None
  landsat_boundary_lats: np.ndarray | None = None
  landsat_boundary_lngs: np.ndarray | None = None


def _require_utc_datetime(value):
  """Validates that ``value`` is timezone-aware and converts it to UTC."""
  if value.tzinfo is None:
    raise ValueError(
        f"scan_start_time must be timezone-aware, got naive datetime: {value!r}"
    )
  return value.astimezone(datetime.timezone.utc)


def _normalize_goes_channel(channel):
  """Validates and normalizes a GOES ABI channel string (e.g. 'C02')."""
  normalized = channel.strip().upper()
  if not re.fullmatch(r"C\d{2}", normalized):
    raise ValueError(
        f"Invalid GOES ABI channel {channel!r}; expected format like 'C02'."
    )
  return normalized


def _normalize_himawari_channel(channel):
  """Validates and normalizes a Himawari AHI channel string (e.g. 'B14')."""
  normalized = channel.strip().upper()
  if not re.fullmatch(r"B(0[1-9]|1[0-6])", normalized):
    raise ValueError(
        f"Invalid Himawari AHI channel {channel!r}; expected 'B01'..'B16'."
    )
  return normalized


def _write_stream_atomically(stream, dest_path):
  """Writes a binary stream to ``dest_path`` via a temp file + os.replace."""
  dest_dir = os.path.dirname(os.path.abspath(dest_path))
  os.makedirs(dest_dir, exist_ok=True)
  tmp_path = None
  succeeded = False
  try:
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=dest_dir, prefix=".tmp_", delete=False
    ) as tmp_file:
      tmp_path = tmp_file.name
      shutil.copyfileobj(stream, tmp_file)
    os.replace(tmp_path, dest_path)
    succeeded = True
  finally:
    if not succeeded and tmp_path is not None and os.path.exists(tmp_path):
      os.remove(tmp_path)


def _download_gcs_file_atomically(
    filesystem,
    remote_path,
    local_path,
):
  """Downloads a GCS object to ``local_path`` via a temp file + os.replace."""
  dest_dir = os.path.dirname(os.path.abspath(local_path))
  os.makedirs(dest_dir, exist_ok=True)
  with tempfile.NamedTemporaryFile(
      dir=dest_dir, prefix=".tmp_", delete=False
  ) as tmp_file:
    tmp_path = tmp_file.name
  succeeded = False
  try:
    filesystem.get(remote_path, tmp_path)
    os.replace(tmp_path, local_path)
    succeeded = True
  finally:
    if not succeeded and os.path.exists(tmp_path):
      os.remove(tmp_path)


def _sample_area_lonlat(
    area_def,
):
  """Samples a 25x25 grid on ``area_def`` and returns finite ``(lons, lats)``."""
  sample_cols = np.linspace(-0.5, area_def.width - 0.5, 25)
  sample_rows = np.linspace(-0.5, area_def.height - 0.5, 25)
  col_grid, row_grid = np.meshgrid(sample_cols, sample_rows)
  lons, lats = area_def.get_lonlat_from_array_coordinates(
      col_grid.ravel(), row_grid.ravel()
  )
  valid_lonlat = np.isfinite(lons) & np.isfinite(lats)
  if not np.any(valid_lonlat):
    raise ValueError(
        f"AreaDefinition {area_def.area_id!r} produced no finite lon/lat "
        "coordinates."
    )
  return lons[valid_lonlat], lats[valid_lonlat]


def _sample_area_geos_y(
    area_def,
    geos_area,
    disk_name,
):
  """Samples a 25x25 grid on ``area_def`` and projects to geostationary y."""
  valid_lons, valid_lats = _sample_area_lonlat(area_def)

  _, geos_y = geos_area.get_projection_coordinates_from_lonlat(
      valid_lons, valid_lats
  )
  finite_geos_y = geos_y[np.isfinite(geos_y)]
  if finite_geos_y.size == 0:
    raise ValueError(
        f"AreaDefinition {area_def.area_id!r} (lat range "
        f"[{float(np.min(valid_lats)):.2f}, "
        f"{float(np.max(valid_lats)):.2f}] deg) falls outside the "
        f"{disk_name} disk."
    )
  return finite_geos_y


def solar_zenith_angle_range(
    area_def,
    scan_start_time,
):
  """Computes the ``(min_sza_deg, max_sza_deg)`` solar zenith angle over an area.

  Evaluates ``pyorbital.astronomy.sun_zenith_angle`` on a 25x25 grid spanning
  ``area_def`` at ``scan_start_time``. This matches the solar zenith angle
  convention used by Satpy's ``SunZenithCorrector`` and ``DayNightCompositor``.

  Args:
      area_def: Target pyresample AreaDefinition.
      scan_start_time: Timezone-aware UTC scan start time.

  Returns:
      Tuple ``(min_sza_deg, max_sza_deg)`` in degrees.

  Raises:
      ValueError: If ``scan_start_time`` is naive or ``area_def`` produces no
        finite geographic coordinates.
  """
  # pyorbital converts datetime via np.datetime64, which emits a UserWarning if
  # tzinfo is attached; normalize to naive UTC after validating tz-awareness.
  utc_naive = _require_utc_datetime(scan_start_time).replace(tzinfo=None)
  valid_lons, valid_lats = _sample_area_lonlat(area_def)
  sza_deg = astronomy.sun_zenith_angle(utc_naive, valid_lons, valid_lats)
  return float(np.min(sza_deg)), float(np.max(sza_deg))


def recommended_color_schemes(
    satellite,
    area_def,
    scan_start_time,
    max_daytime_sza_deg = DAYTIME_SZA_THRESHOLD_DEG,
):
  """Returns applicable contrail color schemes for a platform and lighting state.

  For nighttime scenes where the minimum solar zenith angle across ``area_def``
  is at least ``max_daytime_sza_deg`` (default 90 deg), solar reflectance bands
  have no signal: ``daytime_ash_rgb`` produces a uniform blank white image and
  the day/night blend reduces identically to the infrared Ash scheme. In that
  case only the thermal infrared schemes are returned. Daytime and
  terminator-crossing twilight scenes (``min_sza_deg < max_daytime_sza_deg``)
  include the daytime and blended schemes where supported by the platform.

  Args:
      satellite: Expanded OpenContrails satellite identifier (e.g. ``'GOES-16
        ABI'``, ``'Meteosat-12 FCI'``, ``'Himawari AHI'``).
      area_def: Target pyresample AreaDefinition.
      scan_start_time: Timezone-aware scan start time.
      max_daytime_sza_deg: Solar zenith angle threshold in degrees at or above
        which the entire scene is treated as nighttime (default ``90.0``).

  Returns:
      Ordered list of recommended Satpy composite names for ``satellite``.

  Raises:
      ValueError: If ``satellite`` is not in ``KNOWN_SATELLITES`` or
        ``scan_start_time`` is naive.
  """
  if satellite not in KNOWN_SATELLITES:
    raise ValueError(
        f"Unknown satellite {satellite!r}; expected one of "
        f"{sorted(KNOWN_SATELLITES)}."
    )

  min_sza_deg, _ = solar_zenith_angle_range(area_def, scan_start_time)
  is_illuminated = min_sza_deg < max_daytime_sza_deg

  if satellite in GOES_PLATFORM_BUCKETS:
    if is_illuminated:
      return ["ash_rgb", "daytime_ash_rgb", "ash_daytime_blend_rgb"]
    return ["ash_rgb"]

  if satellite == "Meteosat-12 FCI":
    if is_illuminated:
      return [
          "ash_rgb",
          "mtg_ash_rgb",
          "daytime_ash_rgb",
          "mtg_ash_daytime_blend_rgb",
      ]
    return ["ash_rgb", "mtg_ash_rgb"]

  return ["ash_rgb"]


# ==============================================================================
# 1. Expanded OpenContrails NetCDF Sample Reader
# ==============================================================================


def fetch_expanded_opencontrails_sample(
    sample_path,
    cache_dir,
    bucket_name = EXPANDED_OPENCONTRAILS_PUBLIC_BUCKET,
):
  """Fetches an Expanded OpenContrails release NetCDF sample anonymously from GCS.

  Downloads a ``.nc`` file from ``gs://expanded_opencontrails_dataset`` using
  anonymous ``gcsfs`` credentials into ``cache_dir`` (preserving the
  ``<dataset>/<split>/<filename>`` layout via atomic writes) and reuses cached
  non-empty files on repeat calls.

  Args:
      sample_path: Either a bucket-relative object path (e.g.
        ``'goes16_abi_landsat_colocated/train/6983753000004482.nc'``) or a full
        ``gs://`` URI (e.g.
        ``'gs://expanded_opencontrails_dataset/goes18_abi/train/...'``).
      cache_dir: Local directory in which to cache downloaded sample files.
      bucket_name: Public GCS bucket name used when ``sample_path`` is relative
        (default ``'expanded_opencontrails_dataset'``).

  Returns:
      Local filesystem path to the cached ``.nc`` file.

  Raises:
      ValueError: If ``sample_path`` is empty, does not end in ``.nc``, or
        contains invalid path segments (such as ``..`` or backslashes).
      FileNotFoundError: If the requested sample does not exist in GCS.
  """
  cleaned = sample_path.strip()
  if not cleaned:
    raise ValueError("sample_path must be a non-empty GCS path or URI.")
  if cleaned.startswith("gs://"):
    remainder = cleaned[len("gs://") :]
    if "/" not in remainder:
      raise ValueError(
          f"Invalid GCS URI {sample_path!r}; expected 'gs://<bucket>/<path>'."
      )
    target_bucket, object_path = remainder.split("/", 1)
    if not target_bucket or not object_path:
      raise ValueError(
          f"Invalid GCS URI {sample_path!r}; expected 'gs://<bucket>/<path>'."
      )
  else:
    target_bucket = bucket_name
    object_path = cleaned.lstrip("/")

  if "\\" in object_path or not object_path.lower().endswith(".nc"):
    raise ValueError(
        f"Invalid Expanded OpenContrails sample path {sample_path!r}; expected "
        "a '.nc' object path such as "
        "'goes16_abi_ocean/train/<record_id>.nc'."
    )
  segments = object_path.split("/")
  if any(seg in ("", ".", "..") for seg in segments):
    raise ValueError(
        "Invalid path segments in Expanded OpenContrails sample path "
        f"{sample_path!r}."
    )

  cache_root = os.path.realpath(os.fspath(cache_dir))
  local_path = os.path.realpath(os.path.join(cache_root, *segments))
  if os.path.commonpath([cache_root, local_path]) != cache_root:
    raise ValueError(
        f"Sample path {sample_path!r} resolves outside cache_dir "
        f"{os.fspath(cache_dir)!r}."
    )

  if os.path.exists(local_path) and os.path.getsize(local_path) > 0:
    return local_path

  # Imported lazily so unit tests without gcsfs can still import this module.
  import gcsfs  # pylint: disable=g-import-not-at-top

  filesystem = gcsfs.GCSFileSystem(token="anon")
  remote_path = f"{target_bucket}/{object_path}"
  if not filesystem.exists(remote_path):
    raise FileNotFoundError(
        f"Expanded OpenContrails sample not found in GCS: gs://{remote_path}"
    )
  _download_gcs_file_atomically(filesystem, remote_path, local_path)
  return local_path


def read_expanded_opencontrails_sample(
    path,
):
  """Reads an Expanded OpenContrails release NetCDF file.

  Note that the release files contain dummy all-zero ``x`` and ``y`` coordinate
  arrays, which are intentionally ignored in favor of the serialized pyresample
  YAML in the ``area_definition`` global attribute.

  Args:
      path: Path to an Expanded OpenContrails release ``.nc`` file.

  Returns:
      An ``ExpandedOpenContrailsSample`` containing the parsed ``area_def``,
      timezone-aware UTC ``scan_start_time``, ``satellite``, and 2D
      ``contrail_mask``.

  Raises:
      ValueError: If ``area_definition`` global attribute or ``contrail_mask``
        variable is missing (e.g. an unsupported original OpenContrails file),
        if ``satellite`` is not a recognized platform string, or if
        ``scan_start_time`` is missing timezone information.
  """
  with xr.open_dataset(path) as dataset:
    if "area_definition" not in dataset.attrs:
      raise ValueError(
          "Missing required 'area_definition' global attribute in "
          f"{os.fspath(path)}; Expanded OpenContrails release files require "
          "'area_definition' and 'contrail_mask' (original OpenContrails files "
          "are not supported)."
      )
    if "contrail_mask" not in dataset:
      raise ValueError(
          "Missing required 'contrail_mask' variable in "
          f"{os.fspath(path)}; Expanded OpenContrails release files require "
          "'area_definition' and 'contrail_mask'."
      )
    satellite = str(dataset.attrs["satellite"])
    if satellite not in KNOWN_SATELLITES:
      raise ValueError(
          f"Unknown satellite {satellite!r} in {os.fspath(path)}; "
          f"expected one of {sorted(KNOWN_SATELLITES)}."
      )

    scan_start_raw = str(dataset.attrs["scan_start_time"])
    scan_start_time = _require_utc_datetime(
        datetime.datetime.fromisoformat(scan_start_raw)
    )
    area_def = load_area_from_string(str(dataset.attrs["area_definition"]))
    contrail_mask = np.asarray(dataset["contrail_mask"].values, dtype=bool)

    # Read optional per-labeler and instance masks present across all splits.
    individual_labeler_masks = (
        np.asarray(dataset["individual_labeler_masks"].values, dtype=bool)
        if "individual_labeler_masks" in dataset
        else None
    )
    if "individual_labeler_instance_masks" in dataset:
      individual_labeler_instance_masks = np.asarray(
          dataset["individual_labeler_instance_masks"].values, dtype=bool
      )
    else:
      individual_labeler_instance_masks = None
    num_contrails_per_labeler = (
        np.asarray(dataset["num_contrails_per_labeler"].values, dtype=np.int32)
        if "num_contrails_per_labeler" in dataset
        else None
    )

    # Read optional Landsat collocation metadata present in
    # goes16_abi_landsat_colocated and himawari8_ahi_landsat_colocated files.
    landsat_filename = (
        str(dataset.attrs["landsat_filename"])
        if "landsat_filename" in dataset.attrs
        else None
    )
    landsat_mask = (
        np.asarray(dataset["landsat_mask"].values, dtype=bool)
        if "landsat_mask" in dataset
        else None
    )
    has_boundary_lats = "landsat_boundary_lats" in dataset
    has_boundary_lngs = "landsat_boundary_lngs" in dataset
    if has_boundary_lats != has_boundary_lngs:
      raise ValueError(
          f"Incomplete Landsat boundary coordinates in {os.fspath(path)}: "
          "expected both 'landsat_boundary_lats' and 'landsat_boundary_lngs'."
      )
    if has_boundary_lats:
      landsat_boundary_lats = np.asarray(
          dataset["landsat_boundary_lats"].values, dtype=np.float64
      )
      landsat_boundary_lngs = np.asarray(
          dataset["landsat_boundary_lngs"].values, dtype=np.float64
      )
      if landsat_boundary_lats.shape != landsat_boundary_lngs.shape:
        raise ValueError(
            f"Mismatched Landsat boundary shapes in {os.fspath(path)}: "
            f"lats {landsat_boundary_lats.shape} vs "
            f"lngs {landsat_boundary_lngs.shape}."
        )
    else:
      landsat_boundary_lats = None
      landsat_boundary_lngs = None

  return ExpandedOpenContrailsSample(
      area_def=area_def,
      scan_start_time=scan_start_time,
      satellite=satellite,
      contrail_mask=contrail_mask,
      individual_labeler_masks=individual_labeler_masks,
      individual_labeler_instance_masks=individual_labeler_instance_masks,
      num_contrails_per_labeler=num_contrails_per_labeler,
      landsat_filename=landsat_filename,
      landsat_mask=landsat_mask,
      landsat_boundary_lats=landsat_boundary_lats,
      landsat_boundary_lngs=landsat_boundary_lngs,
  )


# ==============================================================================
# 2. GOES-R ABI L1b Selection & Anonymous GCS Fetching
# ==============================================================================


def select_goes_l1b_files(
    remote_paths,
    scan_start_time,
    channels,
    satellite = "GOES-16 ABI",
):
  """Selects unique GOES ABI L1b RadF files per channel from a directory listing.

  Matches files against the
  ``OR_ABI-L1b-RadF-M?C{ch}_{platform}_s{YYYYDDDHHMM}...``
  naming convention at minute precision (since ABI Full Disk ``s`` timestamps
  include tenths of a second and Expanded OpenContrails ``scan_start_time`` is
  rounded to integer seconds), enforcing exactly one matching file per channel.

  Args:
      remote_paths: Candidate GCS object paths or filenames from the scan's UTC
        hour directory.
      scan_start_time: Timezone-aware scan start time.
      channels: Requested GOES ABI channel names (e.g. ``['C02', 'C14']``).
      satellite: Expanded OpenContrails satellite identifier (default ``'GOES-16
        ABI'``).

  Returns:
      Selected paths ordered to match ``channels``.

  Raises:
      ValueError: If ``satellite`` or any channel name is invalid, if
        ``scan_start_time`` is naive, or if multiple files match a channel.
      FileNotFoundError: If any requested channel has no matching file.
  """
  if satellite not in GOES_PLATFORM_BUCKETS:
    raise ValueError(
        f"Unsupported GOES satellite {satellite!r}; expected one of "
        f"{sorted(GOES_PLATFORM_BUCKETS)}."
    )
  _, expected_platform = GOES_PLATFORM_BUCKETS[satellite]
  utc_time = _require_utc_datetime(scan_start_time)
  target_minute = utc_time.strftime("%Y%j%H%M")
  normalized_channels = [_normalize_goes_channel(ch) for ch in channels]

  matches_by_channel: dict[str, list[str]] = {
      ch: [] for ch in normalized_channels
  }
  for path in remote_paths:
    basename = os.path.basename(path)
    match = _GOES_RADF_FILENAME_RE.match(basename)
    if match is None:
      continue
    if match.group("platform") != expected_platform:
      continue
    if match.group("start_minute") != target_minute:
      continue
    channel = match.group("channel")
    if channel in matches_by_channel:
      matches_by_channel[channel].append(path)

  selected_paths: list[str] = []
  for channel in normalized_channels:
    channel_matches = sorted(matches_by_channel[channel])
    if not channel_matches:
      raise FileNotFoundError(
          f"No {satellite} ABI-L1b-RadF file found for channel {channel} at "
          f"{utc_time.isoformat()} (minute prefix s{target_minute})."
      )
    if len(channel_matches) > 1:
      raise ValueError(
          f"Ambiguous {satellite} ABI-L1b-RadF match for channel {channel} at "
          f"{utc_time.isoformat()} (minute prefix s{target_minute}): "
          f"{channel_matches}"
      )
    selected_paths.append(channel_matches[0])

  return selected_paths


def fetch_goes_l1b(
    scan_start_time,
    channels,
    cache_dir,
    satellite = "GOES-16 ABI",
):
  """Fetches GOES ABI L1b RadF NetCDF files anonymously from public GCS.

  Args:
      scan_start_time: Timezone-aware scan start time.
      channels: Requested GOES ABI channel names (e.g. ``['C02', 'C04', 'C06',
        'C11', 'C14', 'C15']``).
      cache_dir: Local directory in which to cache downloaded NetCDF files.
      satellite: Expanded OpenContrails satellite identifier (supports
        ``'GOES-16 ABI'``, ``'GOES-17 ABI'``, ``'GOES-18 ABI'``, ``'GOES-19
        ABI'``).

  Returns:
      List of local file paths in ``cache_dir``, ordered to match ``channels``.

  Raises:
      ValueError: If ``satellite`` is unsupported, ``scan_start_time`` is
        naive, or a channel match is ambiguous.
      FileNotFoundError: If any requested channel is missing from GCS.
  """
  if satellite not in GOES_PLATFORM_BUCKETS:
    raise ValueError(
        f"Unsupported GOES satellite {satellite!r}; expected one of "
        f"{sorted(GOES_PLATFORM_BUCKETS)}."
    )
  bucket_name, _ = GOES_PLATFORM_BUCKETS[satellite]
  utc_time = _require_utc_datetime(scan_start_time)
  hour_prefix = f"{bucket_name}/ABI-L1b-RadF/{utc_time:%Y/%j/%H}"

  # Imported lazily so unit tests without gcsfs can
  # still import this module and test selection/IO logic.
  import gcsfs  # pylint: disable=g-import-not-at-top

  filesystem = gcsfs.GCSFileSystem(token="anon")
  remote_candidates = filesystem.glob(f"{hour_prefix}/*.nc")
  selected_remote_paths = select_goes_l1b_files(
      remote_paths=remote_candidates,
      scan_start_time=utc_time,
      channels=channels,
      satellite=satellite,
  )

  cache_dir_str = os.fspath(cache_dir)
  os.makedirs(cache_dir_str, exist_ok=True)
  local_paths: list[str] = []
  for remote_path in selected_remote_paths:
    local_path = os.path.join(cache_dir_str, os.path.basename(remote_path))
    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
      _download_gcs_file_atomically(filesystem, remote_path, local_path)
    local_paths.append(local_path)

  return local_paths


# ==============================================================================
# 3. MTG FCI L1c Repeat-Cycle Matching & Local File Discovery
# ==============================================================================


def _floor_to_repeat_cycle_start(
    scan_start_time,
    period_minutes = 10,
):
  """Floors a UTC datetime to the nominal start of its FCI repeat cycle."""
  utc_time = _require_utc_datetime(scan_start_time)
  floored_minute = (utc_time.minute // period_minutes) * period_minutes
  return utc_time.replace(minute=floored_minute, second=0, microsecond=0)


def _fci_nominal_repeat_cycle_start(
    observation_start_time,
    repeat_cycle_in_day,
    coverage,
):
  """Computes nominal FCI repeat-cycle start matching Satpy's fci_l1c_nc reader.

  In Satpy ``fci_l1c_nc.yaml``, the filename's ``{start_time}`` field (between
  ``_{facility}_{environment}_`` and ``_{end_time}_``) is the per-chunk
  observation start time, which advances ~10 minutes across chunks 0001..0040
  of a single Full Disk scan. Satpy computes the repeat cycle's nominal start
  time as ``midnight(observation_start_time) + (repeat_cycle_in_day - 1) *
  rc_period_min``.

  Args:
      observation_start_time: Per-chunk UTC observation start time parsed from
        the FCI filename.
      repeat_cycle_in_day: 1-indexed repeat cycle number within the UTC day.
      coverage: FCI coverage code (``'FD'`` or ``'Q4'``).

  Returns:
      Timezone-aware UTC datetime for the nominal repeat-cycle start.
  """
  if coverage not in _FCI_COVERAGE_REPEAT_CYCLE_MINUTES:
    raise ValueError(
        f"Unsupported FCI coverage {coverage!r}; expected one of "
        f"{sorted(_FCI_COVERAGE_REPEAT_CYCLE_MINUTES)}."
    )
  period_minutes = _FCI_COVERAGE_REPEAT_CYCLE_MINUTES[coverage]
  rc_date = observation_start_time.replace(
      hour=0, minute=0, second=0, microsecond=0
  )
  return rc_date + datetime.timedelta(
      minutes=(repeat_cycle_in_day - 1) * period_minutes
  )


def filter_fci_l1c_files(
    paths,
    scan_start_time,
):
  """Filters FCI L1c paths to FDHSI and HRFI CHK-BODY chunks for one cycle.

  Args:
      paths: Candidate NetCDF file paths.
      scan_start_time: Timezone-aware scan start time within the target
        10-minute FCI repeat cycle.

  Returns:
      Tuple ``(fdhsi_paths, hrfi_paths)`` sorted lexicographically.
  """
  target_rc_start = _floor_to_repeat_cycle_start(scan_start_time)
  fdhsi_paths: list[str] = []
  hrfi_paths: list[str] = []

  for path in paths:
    basename = os.path.basename(path)
    match = _FCI_BODY_CHUNK_RE.match(basename)
    if match is None:
      continue
    coverage = match.group("coverage")
    if coverage not in _FCI_COVERAGE_REPEAT_CYCLE_MINUTES:
      continue
    obs_start = datetime.datetime.strptime(
        match.group("start_time"), "%Y%m%d%H%M%S"
    ).replace(tzinfo=datetime.timezone.utc)
    repeat_cycle = int(match.group("repeat_cycle"))
    nominal_start = _fci_nominal_repeat_cycle_start(
        obs_start, repeat_cycle, coverage
    )
    if nominal_start != target_rc_start:
      continue

    product = match.group("product")
    if product == "FDHSI":
      fdhsi_paths.append(path)
    elif product == "HRFI":
      hrfi_paths.append(path)

  return sorted(fdhsi_paths), sorted(hrfi_paths)


def find_local_fci_l1c(
    data_dir,
    scan_start_time,
):
  """Finds local MTG FCI L1c FDHSI and HRFI CHK-BODY files for a repeat cycle.

  Searches ``data_dir`` recursively for ``*.nc`` files matching Satpy's
  ``fci_l1c_nc.yaml`` ``fci_l1c_fdhsi`` and ``fci_l1c_hrfi`` body-chunk patterns
  whose nominal repeat-cycle start time matches ``scan_start_time``.

  Args:
      data_dir: Root directory containing local FCI L1c NetCDF files (flat or
        nested under subdirectories such as ``fdhsi/`` and ``hrfi/``).
      scan_start_time: Timezone-aware scan start time within the repeat cycle.

  Returns:
      Sorted list of matching FDHSI and HRFI ``CHK-BODY`` file paths.

  Raises:
      FileNotFoundError: If either FDHSI or HRFI body-chunk files are missing
        for the target repeat cycle, with guidance on the missing collection(s).
  """
  data_dir_str = os.fspath(data_dir)
  target_rc_start = _floor_to_repeat_cycle_start(scan_start_time)
  candidate_paths = glob.glob(
      os.path.join(data_dir_str, "**", "*.nc"), recursive=True
  )
  fdhsi_paths, hrfi_paths = filter_fci_l1c_files(
      candidate_paths, target_rc_start
  )

  missing_products: list[str] = []
  if not fdhsi_paths:
    missing_products.append(f"FDHSI ({FCI_FDHSI_COLLECTION_ID})")
  if not hrfi_paths:
    missing_products.append(f"HRFI ({FCI_HRFI_COLLECTION_ID})")

  if missing_products:
    raise FileNotFoundError(
        "Missing MTG FCI L1c CHK-BODY files for repeat cycle "
        f"{target_rc_start.isoformat()} in {data_dir_str!r}: "
        f"missing {', '.join(missing_products)} "
        f"(found {len(fdhsi_paths)} FDHSI, {len(hrfi_paths)} HRFI files). "
        "Download the overlapping FDHSI and HRFI body chunks for this repeat "
        "cycle using download_fci_l1c_eumdac(...) or stage them locally."
    )

  return fdhsi_paths + hrfi_paths


# ==============================================================================
# 4. MTG FCI L1c Overlap Estimation & EUMDAC Download
# ==============================================================================


def estimate_fci_body_chunks(
    area_def,
    buffer_chunks = 1,
):
  """Estimates overlapping FCI Full Disk CHK-BODY chunk indices (1..40).

  Method:
      FCI Full Disk scans partition the normalized geostationary elevation
      scan axis ``y in [-5568000, +5568000]`` meters (11,136 1 km rows, South
      to North) into 40 sequential body chunks numbered ``0001`` (southernmost)
      through ``0040`` (northernmost). Because latitude is foreshortened near
      the Earth limb, we sample a 25x25 grid over ``area_def``, convert grid
      coordinates to geographic ``(lon, lat)`` via
      ``area_def.get_lonlat_from_array_coordinates``, project ``(lon, lat)``
      into the MTG FCI geostationary coordinate system via
      ``_MTG_FULL_DISK_AREA.get_projection_coordinates_from_lonlat``, and map
      the resulting ``[geos_y_min, geos_y_max]`` span linearly onto chunks
      ``1..40`` with ``±buffer_chunks`` padding to accommodate variable swath
      row boundaries.

  Args:
      area_def: Target pyresample AreaDefinition.
      buffer_chunks: Non-negative chunk margin added on both south and north
        sides (default ``1``).

  Returns:
      Inclusive ``(min_chunk, max_chunk)`` integer bounds in ``[1, 40]``.

  Raises:
      ValueError: If ``buffer_chunks`` is negative or no points project onto the
        MTG FCI Earth disk.
  """
  if buffer_chunks < 0:
    raise ValueError(
        f"buffer_chunks must be non-negative, got {buffer_chunks}."
    )

  finite_geos_y = _sample_area_geos_y(area_def, _MTG_FULL_DISK_AREA, "MTG FCI")

  disk_span_meters = 2.0 * _MTG_HALF_DISK_METERS
  frac_south = float(
      np.clip(
          (finite_geos_y.min() + _MTG_HALF_DISK_METERS) / disk_span_meters,
          0.0,
          1.0,
      )
  )
  frac_north = float(
      np.clip(
          (finite_geos_y.max() + _MTG_HALF_DISK_METERS) / disk_span_meters,
          0.0,
          1.0,
      )
  )
  min_chunk = max(
      1, math.floor(frac_south * _MTG_FULL_DISK_CHUNKS) + 1 - buffer_chunks
  )
  max_chunk = min(
      _MTG_FULL_DISK_CHUNKS,
      math.floor(frac_north * _MTG_FULL_DISK_CHUNKS) + 1 + buffer_chunks,
  )
  return min_chunk, max_chunk


def _product_sensing_start_utc(product):
  """Returns an EUMDAC product's sensing_start as a UTC datetime."""
  sensing_start = product.sensing_start
  if sensing_start.tzinfo is None:
    return sensing_start.replace(tzinfo=datetime.timezone.utc)
  return sensing_start.astimezone(datetime.timezone.utc)


def download_fci_l1c_eumdac(
    scan_start_time,
    area_def,
    data_dir,
    consumer_key,
    consumer_secret,
):
  """Downloads overlapping MTG FCI L1c FDHSI & HRFI chunks via EUMDAC.

  Live Data Store downloads require EUMETSAT Data Store API credentials
  (``consumer_key`` and ``consumer_secret`` from
  https://api.eumetsat.int/api-key/).

  Searches both ``EO:EUM:DAT:0662`` (FDHSI) and ``EO:EUM:DAT:0665`` (HRFI) for
  the Full Disk product matching the repeat cycle of ``scan_start_time``, and
  downloads only the ``CHK-BODY`` NetCDF entries whose chunk numbers overlap
  ``area_def`` (with a ±1 chunk margin via ``estimate_fci_body_chunks``).

  Args:
      scan_start_time: Timezone-aware scan start time within the target
        10-minute FCI repeat cycle.
      area_def: Target pyresample AreaDefinition used to select overlapping body
        chunks.
      data_dir: Local directory to save downloaded NetCDF files.
      consumer_key: EUMETSAT Data Store API consumer key.
      consumer_secret: EUMETSAT Data Store API consumer secret.

  Returns:
      Sorted list of local paths to the downloaded FDHSI and HRFI body chunks.

  Raises:
      ValueError: If credentials are empty, ``scan_start_time`` is naive, or
        ``area_def`` falls outside the MTG disk.
      FileNotFoundError: If no matching FDHSI or HRFI product or body chunks are
        found in the EUMETSAT Data Store.
  """
  if not consumer_key or not consumer_secret:
    raise ValueError(
        "EUMETSAT Data Store consumer_key and consumer_secret must be"
        " non-empty. Obtain credentials at https://api.eumetsat.int/api-key/."
    )

  # Imported lazily so environments without eumdac or credentials can use the
  # rest of this module.
  import eumdac  # pylint: disable=g-import-not-at-top

  rc_start = _floor_to_repeat_cycle_start(scan_start_time)
  search_start = rc_start - datetime.timedelta(minutes=5)
  search_end = rc_start + datetime.timedelta(minutes=5)

  min_chunk, max_chunk = estimate_fci_body_chunks(area_def, buffer_chunks=1)
  chunk_suffixes = tuple(
      f"_{chunk_num:04d}.nc" for chunk_num in range(min_chunk, max_chunk + 1)
  )

  token = eumdac.AccessToken((consumer_key, consumer_secret))
  datastore = eumdac.DataStore(token)

  data_dir_str = os.fspath(data_dir)
  os.makedirs(data_dir_str, exist_ok=True)
  local_paths: list[str] = []

  for collection_id in (FCI_FDHSI_COLLECTION_ID, FCI_HRFI_COLLECTION_ID):
    collection = datastore.get_collection(collection_id)
    products = list(collection.search(dtstart=search_start, dtend=search_end))
    if not products:
      raise FileNotFoundError(
          f"No products found in {collection_id} between "
          f"{search_start.isoformat()} and {search_end.isoformat()}."
      )

    matched_product = min(
        products,
        key=lambda prod: abs(
            (_product_sensing_start_utc(prod) - rc_start).total_seconds()
        ),
    )
    if (
        abs(
            (
                _product_sensing_start_utc(matched_product) - rc_start
            ).total_seconds()
        )
        >= 300
    ):
      raise FileNotFoundError(
          f"No {collection_id} product sensing_start matched repeat cycle "
          f"{rc_start.isoformat()}; closest was "
          f"{_product_sensing_start_utc(matched_product).isoformat()}."
      )

    matching_entries = [
        entry
        for entry in matched_product.entries
        if "CHK-BODY" in entry and entry.endswith(chunk_suffixes)
    ]
    if not matching_entries:
      raise FileNotFoundError(
          f"No CHK-BODY entries for chunks {min_chunk:04d}..{max_chunk:04d} "
          f"found in product {matched_product} ({collection_id})."
      )

    for entry in sorted(matching_entries):
      local_path = os.path.join(data_dir_str, os.path.basename(entry))
      if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
        with matched_product.open(entry=entry) as remote_stream:
          _write_stream_atomically(remote_stream, local_path)
      local_paths.append(local_path)

  return sorted(local_paths)


# ==============================================================================
# 5. Himawari-8/9 AHI HSD Selection & Anonymous GCS Fetching
# ==============================================================================


def resolve_himawari_platform(
    satellite,
    scan_start_time,
):
  """Resolves a Himawari satellite label to ``(gcs_bucket, hsd_platform_code)``.

  For generic ``'Himawari AHI'``, switches from Himawari-8 (``H08``) to
  Himawari-9 (``H09``) at the operational handover on ``2022-12-13 05:00 UTC``.

  Args:
      satellite: Expanded OpenContrails satellite identifier (``'Himawari
        AHI'``, ``'Himawari-8 AHI'``, or ``'Himawari-9 AHI'``).
      scan_start_time: Timezone-aware scan start time.

  Returns:
      Tuple ``(bucket_name, platform_code)`` such as ``('noaa-himawari8',
      'H08')``.

  Raises:
      ValueError: If ``satellite`` is unsupported or ``scan_start_time`` is
        naive.
  """
  utc_time = _require_utc_datetime(scan_start_time)
  if satellite in HIMAWARI_PLATFORM_BUCKETS:
    return HIMAWARI_PLATFORM_BUCKETS[satellite]
  if satellite == "Himawari AHI":
    if utc_time >= _HIMAWARI_HANDOVER_TIME_UTC:
      return HIMAWARI_PLATFORM_BUCKETS["Himawari-9 AHI"]
    return HIMAWARI_PLATFORM_BUCKETS["Himawari-8 AHI"]
  raise ValueError(
      f"Unsupported Himawari satellite {satellite!r}; expected 'Himawari AHI' "
      f"or one of {sorted(HIMAWARI_PLATFORM_BUCKETS)}."
  )


def estimate_himawari_segments(
    area_def,
    buffer_segments = 1,
):
  """Estimates overlapping Himawari Full Disk segment indices (1..10).

  Method:
      Himawari AHI Full Disk scans partition the normalized geostationary
      elevation scan axis ``y in [-5499999.9012, +5499999.9012]`` meters (5,500
      2 km rows, **North to South**) into 10 sequential strips numbered ``01``
      (northernmost) through ``10`` (southernmost). We sample a 25x25 grid over
      ``area_def``, project ``(lon, lat)`` into ``_HIMAWARI_FULL_DISK_AREA``,
      and map ``[geos_y_max, geos_y_min]`` onto segments ``1..10`` with
      ``±buffer_segments`` padding.

  Args:
      area_def: Target pyresample AreaDefinition.
      buffer_segments: Non-negative segment margin added on both north and south
        sides (default ``1``).

  Returns:
      Inclusive ``(min_segment, max_segment)`` integer bounds in ``[1, 10]``.

  Raises:
      ValueError: If ``buffer_segments`` is negative or no points project onto
      the
        Himawari AHI Earth disk.
  """
  if buffer_segments < 0:
    raise ValueError(
        f"buffer_segments must be non-negative, got {buffer_segments}."
    )

  finite_geos_y = _sample_area_geos_y(
      area_def, _HIMAWARI_FULL_DISK_AREA, "Himawari AHI"
  )

  # Segments run North -> South (S0110 at +4.4M..+5.5M, S1010 at -5.5M..-4.4M).
  disk_span_meters = 2.0 * _HIMAWARI_HALF_DISK_METERS
  frac_north = float(
      np.clip(
          (_HIMAWARI_HALF_DISK_METERS - finite_geos_y.max()) / disk_span_meters,
          0.0,
          1.0,
      )
  )
  frac_south = float(
      np.clip(
          (_HIMAWARI_HALF_DISK_METERS - finite_geos_y.min()) / disk_span_meters,
          0.0,
          1.0,
      )
  )
  min_segment = max(
      1,
      math.floor(frac_north * _HIMAWARI_FULL_DISK_SEGMENTS)
      + 1
      - buffer_segments,
  )
  max_segment = min(
      _HIMAWARI_FULL_DISK_SEGMENTS,
      math.floor(frac_south * _HIMAWARI_FULL_DISK_SEGMENTS)
      + 1
      + buffer_segments,
  )
  return min_segment, max_segment


def select_himawari_hsd_files(
    remote_paths,
    scan_start_time,
    channels = HIMAWARI_ASH_CHANNELS,
    satellite = "Himawari AHI",
    area_def = None,
    buffer_segments = 1,
):
  """Selects Himawari AHI FLDK HSD files per channel from a directory listing.

  Handles both single-file full-disk scans (``S0101``, pre-2020) and
  10-segment scans (``S0110``..``S1010``). When both ``S0101`` and 10-segment
  files exist in the same directory (2019-12-10 through 2019-12-31), selects
  only the 10-segment set so partial-disk downloads only pull overlapping
  segments.

  Args:
      remote_paths: Candidate GCS object paths or filenames from the scan's
        10-minute UTC directory.
      scan_start_time: Timezone-aware scan start time within the target
        10-minute repeat cycle.
      channels: Requested Himawari AHI band names (default ``('B11', 'B14',
        'B15')``).
      satellite: Expanded OpenContrails satellite identifier (``'Himawari
        AHI'``, ``'Himawari-8 AHI'``, or ``'Himawari-9 AHI'``).
      area_def: Optional target pyresample AreaDefinition used to filter
        10-segment scans to overlapping strips via
        ``estimate_himawari_segments``. If ``None``, selects all segments
        ``1..10``.
      buffer_segments: Non-negative segment margin passed to
        ``estimate_himawari_segments`` when ``area_def`` is provided.

  Returns:
      Selected paths ordered by ``channels`` and ascending segment number.

  Raises:
      ValueError: If ``satellite``, any channel, or ``buffer_segments`` is
        invalid, ``scan_start_time`` is naive, ``area_def`` falls outside the
        Himawari disk, or multiple files match the same channel and segment.
      FileNotFoundError: If any requested channel or required segment is
        missing.
  """
  if buffer_segments < 0:
    raise ValueError(
        f"buffer_segments must be non-negative, got {buffer_segments}."
    )
  rc_start = _floor_to_repeat_cycle_start(scan_start_time, period_minutes=10)
  _, expected_platform = resolve_himawari_platform(satellite, rc_start)
  target_date = rc_start.strftime("%Y%m%d")
  target_time = rc_start.strftime("%H%M")
  normalized_channels = list(
      dict.fromkeys(_normalize_himawari_channel(ch) for ch in channels)
  )

  if area_def is not None:
    min_seg, max_seg = estimate_himawari_segments(
        area_def, buffer_segments=buffer_segments
    )
  else:
    min_seg, max_seg = 1, _HIMAWARI_FULL_DISK_SEGMENTS

  matches_by_channel: dict[str, dict[int, dict[int, list[str]]]] = {
      ch: {} for ch in normalized_channels
  }
  for path in remote_paths:
    basename = os.path.basename(path)
    match = _HIMAWARI_HSD_FILENAME_RE.match(basename)
    if match is None:
      continue
    if match.group("platform") != expected_platform:
      continue
    if match.group("scan_date") != target_date:
      continue
    if match.group("scan_time") != target_time:
      continue
    channel = match.group("channel")
    if channel not in matches_by_channel:
      continue
    total_segments = int(match.group("total_segments"))
    if total_segments not in (1, _HIMAWARI_FULL_DISK_SEGMENTS):
      continue
    segment = int(match.group("segment"))
    by_total = matches_by_channel[channel].setdefault(total_segments, {})
    by_total.setdefault(segment, []).append(path)

  selected_paths: list[str] = []
  for channel in normalized_channels:
    by_total = matches_by_channel[channel]
    if _HIMAWARI_FULL_DISK_SEGMENTS in by_total:
      target_total = _HIMAWARI_FULL_DISK_SEGMENTS
      required_segments = range(min_seg, max_seg + 1)
    elif 1 in by_total:
      target_total = 1
      required_segments = (1,)
    else:
      raise FileNotFoundError(
          f"No {satellite} ({expected_platform}) AHI-L1b-FLDK file found for "
          f"channel {channel} at {rc_start.isoformat()} "
          f"({target_date}_{target_time})."
      )

    segments_map = by_total[target_total]
    for seg in required_segments:
      seg_matches = sorted(segments_map.get(seg, ()))
      if not seg_matches:
        raise FileNotFoundError(
            f"Missing {satellite} ({expected_platform}) segment "
            f"S{seg:02d}{target_total:02d} for channel {channel} at "
            f"{rc_start.isoformat()}."
        )
      if len(seg_matches) > 1:
        raise ValueError(
            f"Ambiguous {satellite} ({expected_platform}) match for channel "
            f"{channel} segment S{seg:02d}{target_total:02d} at "
            f"{rc_start.isoformat()}: {seg_matches}"
        )
      selected_paths.append(seg_matches[0])

  return selected_paths


def fetch_himawari_hsd(
    scan_start_time,
    cache_dir,
    channels = HIMAWARI_ASH_CHANNELS,
    satellite = "Himawari AHI",
    area_def = None,
    buffer_segments = 1,
):
  """Fetches Himawari AHI L1b FLDK HSD files anonymously from public GCS.

  Decompresses ``.DAT.bz2`` files atomically into ``.DAT`` files in
  ``cache_dir`` so Satpy's ``ahi_hsd`` reader does not create temporary unzipped
  files and cached re-runs skip bzip2 decompression.

  Args:
      scan_start_time: Timezone-aware scan start time within the target
        10-minute repeat cycle.
      cache_dir: Local directory in which to cache decompressed ``.DAT`` files.
      channels: Requested Himawari AHI band names (default ``('B11', 'B14',
        'B15')``).
      satellite: Expanded OpenContrails satellite identifier (``'Himawari
        AHI'``, ``'Himawari-8 AHI'``, or ``'Himawari-9 AHI'``).
      area_def: Optional target pyresample AreaDefinition used to download only
        overlapping segments (``S0110..S1010``) via
        ``estimate_himawari_segments``.
      buffer_segments: Non-negative segment margin passed to
        ``estimate_himawari_segments`` when ``area_def`` is provided.

  Returns:
      List of local ``.DAT`` file paths in ``cache_dir``, ordered to match
      ``select_himawari_hsd_files``.

  Raises:
      ValueError: If ``satellite``, any channel, or ``buffer_segments`` is
        invalid, ``scan_start_time`` is naive, ``area_def`` falls outside the
        Himawari disk, or segment matching is ambiguous.
      FileNotFoundError: If any requested channel or required segment is missing
        from GCS.
  """
  rc_start = _floor_to_repeat_cycle_start(scan_start_time, period_minutes=10)
  bucket_name, _ = resolve_himawari_platform(satellite, rc_start)
  scan_prefix = f"{bucket_name}/AHI-L1b-FLDK/{rc_start:%Y/%m/%d/%H%M}"

  # Imported lazily so unit tests without gcsfs can still import this module
  # and test selection/IO logic.
  import gcsfs  # pylint: disable=g-import-not-at-top

  filesystem = gcsfs.GCSFileSystem(token="anon")
  remote_candidates = filesystem.glob(f"{scan_prefix}/*.DAT*")
  selected_remote_paths = select_himawari_hsd_files(
      remote_paths=remote_candidates,
      scan_start_time=rc_start,
      channels=channels,
      satellite=satellite,
      area_def=area_def,
      buffer_segments=buffer_segments,
  )

  cache_dir_str = os.fspath(cache_dir)
  os.makedirs(cache_dir_str, exist_ok=True)
  local_paths: list[str] = []
  for remote_path in selected_remote_paths:
    remote_basename = os.path.basename(remote_path)
    if remote_basename.endswith(".bz2"):
      local_name = remote_basename[: -len(".bz2")]
    else:
      local_name = remote_basename
    local_path = os.path.join(cache_dir_str, local_name)
    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
      with filesystem.open(remote_path, "rb") as remote_stream:
        if remote_basename.endswith(".bz2"):
          with bz2.BZ2File(remote_stream, "rb") as decompressed_stream:
            _write_stream_atomically(decompressed_stream, local_path)
        else:
          _write_stream_atomically(remote_stream, local_path)
    local_paths.append(local_path)

  return local_paths


# ==============================================================================
# 5. Landsat-8 Level-1 Anonymous GCS Fetching & MTL Parsing
# ==============================================================================


def _normalize_landsat_band(band):
  """Validates and normalizes a Landsat-8 band identifier (e.g. 'B10')."""
  normalized = band.strip().upper()
  if not re.fullmatch(r"B([1-9]|1[01])", normalized):
    raise ValueError(f"Invalid Landsat band {band!r}; expected 'B1'..'B11'.")
  return normalized


def parse_landsat_scene_id(landsat_filename):
  """Extracts and validates the Landsat Level-1 scene ID from a filename.

  Accepts either a band/metadata filename (such as
  ``'LC08_L1TP_044030_20190823_20190903_01_T1_B10.TIF'``) or a bare scene ID
  (``'LC08_L1TP_044030_20190823_20190903_01_T1'``).

  Args:
      landsat_filename: Landsat band filename, path, or bare product ID.

  Returns:
      Validated Landsat scene ID string.

  Raises:
      ValueError: If ``landsat_filename`` does not match the USGS Level-1
        product naming convention.
  """
  basename = os.path.basename(landsat_filename.strip())
  scene_id = _LANDSAT_BAND_SUFFIX_RE.sub("", basename)
  if not _LANDSAT_SCENE_ID_RE.fullmatch(scene_id):
    raise ValueError(
        f"Invalid Landsat Level-1 filename or scene ID {landsat_filename!r}; "
        "expected format like "
        "'LC08_L1TP_044030_20190823_20190903_01_T1_B10.TIF'."
    )
  return scene_id


def landsat_gcs_paths(
    landsat_filename,
    bands = LANDSAT_FALSE_COLOR_BANDS,
    bucket_name = LANDSAT_PUBLIC_BUCKET,
):
  """Constructs public GCS object paths for a Landsat Level-1 scene.

  Maps a USGS Landsat product identifier to its directory layout in
  ``gs://gcp-public-data-landsat``:
  ``<bucket>/<sensor>/<collection>/<path>/<row>/<scene_id>/<scene_id>_<suffix>``.

  Args:
      landsat_filename: Landsat band filename or scene ID from an Expanded
        OpenContrails sample's ``landsat_filename`` attribute.
      bands: Landsat band identifiers to resolve (default ``('B9', 'B10',
        'B11')``).
      bucket_name: Public GCS bucket name (default
        ``'gcp-public-data-landsat'``).

  Returns:
      Tuple ``(mtl_gcs_path, band_gcs_paths)`` where ``mtl_gcs_path`` points to
      the scene's ``_MTL.txt`` file and ``band_gcs_paths`` maps each normalized
      band name to its ``_B<n>.TIF`` GCS path.

  Raises:
      ValueError: If ``landsat_filename`` or any band name is invalid, or if
        ``bands`` is empty.
  """
  if not bands:
    raise ValueError("bands must be a non-empty sequence of Landsat band IDs.")
  scene_id = parse_landsat_scene_id(landsat_filename)
  match = _LANDSAT_SCENE_ID_RE.fullmatch(scene_id)
  assert match is not None
  sensor = match.group("sensor")
  collection = match.group("collection")
  wrs_path = match.group("path")
  wrs_row = match.group("row")

  scene_prefix = (
      f"{bucket_name}/{sensor}/{collection}/{wrs_path}/{wrs_row}/"
      f"{scene_id}/{scene_id}"
  )
  mtl_gcs_path = f"{scene_prefix}_MTL.txt"
  band_gcs_paths: dict[str, str] = {}
  for band in bands:
    normalized_band = _normalize_landsat_band(band)
    band_gcs_paths[normalized_band] = f"{scene_prefix}_{normalized_band}.TIF"
  return mtl_gcs_path, band_gcs_paths


def parse_landsat_mtl(mtl_path):
  """Parses key-value entries from a USGS Landsat ``MTL.txt`` metadata file.

  Args:
      mtl_path: Local path to a Landsat ``*_MTL.txt`` file.

  Returns:
      Dictionary mapping stripped metadata keys to stripped string values
      (with surrounding quotes removed).

  Raises:
      ValueError: If the file contains no ``KEY = VALUE`` metadata entries.
  """
  metadata: dict[str, str] = {}
  with open(mtl_path, "r", encoding="utf-8") as mtl_file:
    for line in mtl_file:
      if " = " not in line:
        continue
      key, raw_value = line.split(" = ", 1)
      metadata[key.strip()] = raw_value.strip().strip('"')
  if not metadata:
    raise ValueError(
        f"No 'KEY = VALUE' metadata entries found in {os.fspath(mtl_path)}."
    )
  return metadata


def fetch_landsat_l1(
    landsat_filename,
    cache_dir,
    bands = LANDSAT_FALSE_COLOR_BANDS,
    bucket_name = LANDSAT_PUBLIC_BUCKET,
):
  """Fetches Landsat Level-1 GeoTIFF bands and ``MTL.txt`` anonymously from GCS.

  Downloads files from ``gs://gcp-public-data-landsat`` using anonymous
  ``gcsfs`` credentials into ``cache_dir`` via atomic writes, reusing cached
  non-empty files on repeat calls.

  Args:
      landsat_filename: Landsat band filename or scene ID (e.g.
        ``sample.landsat_filename``).
      cache_dir: Local directory in which to cache downloaded files.
      bands: Requested Landsat band names (default ``('B9', 'B10', 'B11')``).
      bucket_name: Public GCS bucket name (default
        ``'gcp-public-data-landsat'``).

  Returns:
      Tuple ``(local_mtl_path, local_band_paths)`` where ``local_band_paths``
      maps each normalized band name to its cached local ``.TIF`` path.

  Raises:
      ValueError: If ``landsat_filename`` or any requested band is invalid.
      FileNotFoundError: If the scene's ``MTL.txt`` or any requested band
        GeoTIFF does not exist in the public GCS bucket.
  """
  remote_mtl_path, remote_band_paths = landsat_gcs_paths(
      landsat_filename=landsat_filename,
      bands=bands,
      bucket_name=bucket_name,
  )

  # Imported lazily so unit tests without gcsfs can still import this module.
  import gcsfs  # pylint: disable=g-import-not-at-top

  filesystem = gcsfs.GCSFileSystem(token="anon")
  cache_dir_str = os.fspath(cache_dir)
  os.makedirs(cache_dir_str, exist_ok=True)

  def _fetch_one(remote_path):
    local_path = os.path.join(cache_dir_str, os.path.basename(remote_path))
    if not os.path.exists(local_path) or os.path.getsize(local_path) == 0:
      if not filesystem.exists(remote_path):
        raise FileNotFoundError(
            f"Landsat file not found in public GCS bucket: gs://{remote_path}"
        )
      _download_gcs_file_atomically(filesystem, remote_path, local_path)
    return local_path

  local_mtl_path = _fetch_one(remote_mtl_path)
  local_band_paths = {
      band: _fetch_one(remote_path)
      for band, remote_path in remote_band_paths.items()
  }
  return local_mtl_path, local_band_paths
