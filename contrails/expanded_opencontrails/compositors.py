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

"""Satpy compositors and modifiers for contrail false color schemes.

This module implements custom satpy compositors and modifiers for geostationary
satellite data (Meteosat Third Generation FCI and GOES-R ABI):
1. MtgToGoesSbafCompositor: Applies 3rd-order polynomial Spectral Band
   Adjustment Factors (SBAF) mapping MTG FCI infrared channels (ir_87, ir_105,
   ir_123) to GOES-R ABI channels (C11, C13, C14, C15).
   Reference: Piontek et al. (2023), https://www.mdpi.com/2072-4292/15/5/1247
2. MixedResolutionDifferenceCompositor: Upsamples coarser inputs onto the
   finest input grid before computing brightness temperature differences.
3. ReflectanceToRgbChannelModifier: Normalizes solar-zenith-corrected
   reflectances from percentage to fraction [0, 1], applies gamma correction,
   sharpens using a 3x3 Laplacian-style kernel, and inverts the signal
   for the daytime Ash RGB false color scheme.
4. BrightenedCrossfadeCompositor: Performs a channel-brightened cross-fade
   between daytime and nighttime Ash RGB images.

Note: This module uses standard third-party libraries (numpy, scipy,
xarray, dask, satpy) without proprietary dependencies.
"""

from __future__ import annotations

import functools
import itertools
import operator
from typing import Sequence

import dask.array as da
import numpy as np
from satpy.composites.arithmetic import DifferenceCompositor
import satpy.composites.core as satpy_core
from satpy.modifiers.base import ModifierBase
import satpy.resample.base as satpy_resample_base
import scipy.ndimage
import xarray as xr

# ==============================================================================
# Spectral Band Adjustment Factors (SBAF) Coefficients & Intercepts
# ==============================================================================
# Coefficients and intercepts for the polynomial spectral band adjustment
# factors which map the MTG-FCI channels to the GOES-R ABI channels.
#
# Inputs are MTG channels ordered as [ir_87, ir_105, ir_123].
# The 19 polynomial feature terms follow sklearn
# PolynomialFeatures(degree=3, include_bias=False) order (equivalent to
# itertools.combinations_with_replacement over degrees 1, 2, 3).
#
# Outputs correspond to GOES-R ABI channels:
# Index 0: GOES Band 11 (8.4 um, Cloud Top)
# Index 1: GOES Band 13 (10.3 um, Ten Microns)
# Index 2: GOES Band 14 (11.2 um, Eleven Microns)
# Index 3: GOES Band 15 (12.3 um, Twelve Microns)
_MTG_TO_GOES_COEFFS = np.array([
    [
        -3.34361074e00,
        3.80382710e00,
        5.08693328e-01,
        4.61016148e-02,
        -1.50919084e-01,
        8.75794770e-02,
        1.32932336e-01,
        -1.35394234e-01,
        1.99140625e-02,
        2.90349881e-03,
        -6.73630081e-03,
        -1.93786499e-03,
        5.84821477e-04,
        1.24239605e-02,
        -4.41580029e-03,
        4.64568368e-03,
        -1.48158161e-02,
        8.85484706e-03,
        -1.50742438e-03,
    ],
    [
        -2.04735915e-01,
        3.44928865e00,
        -2.26571123e00,
        1.25492356e-02,
        -8.06942299e-02,
        5.69139218e-02,
        7.59823246e-02,
        -8.68755208e-02,
        2.22695017e-02,
        3.87797422e-04,
        -1.10987405e-03,
        -4.10867271e-05,
        5.82056358e-04,
        1.22898461e-03,
        -6.72434244e-04,
        3.30473253e-04,
        -1.79029356e-03,
        1.32907726e-03,
        -2.44992959e-04,
    ],
    [
        3.00751194e00,
        -5.73663493e00,
        3.75380675e00,
        -1.23831643e-02,
        6.38294716e-02,
        -5.92486767e-02,
        -5.85070840e-02,
        9.50841992e-02,
        -2.89164605e-02,
        -9.79857986e-04,
        5.75007986e-03,
        -2.86587081e-03,
        -1.03086573e-02,
        9.22628648e-03,
        -1.71586828e-03,
        5.91804598e-03,
        -7.54418722e-03,
        2.91218768e-03,
        -3.91953001e-04,
    ],
    [
        4.72569858e-01,
        -5.93395963e-01,
        1.11449702e00,
        -1.07351188e-02,
        3.00309011e-02,
        -1.18151386e-02,
        -1.89636662e-02,
        1.16554543e-02,
        -8.61969062e-05,
        -2.08960756e-04,
        1.01986426e-03,
        -3.75532305e-04,
        -1.34287341e-03,
        5.92471223e-04,
        9.39227042e-05,
        5.09644512e-04,
        -1.56391347e-04,
        -1.47652167e-04,
        1.52366426e-05,
    ],
])
_MTG_TO_GOES_COEFFS.setflags(write=False)

_MTG_TO_GOES_INTERCEPTS = np.array(
    [0.53502999, 0.794885, -1.07331863, -0.16461928]
)
_MTG_TO_GOES_INTERCEPTS.setflags(write=False)

_GOES_BAND_NAME_TO_INDEX: dict[str, int] = {
    "C11": 0,
    "C13": 1,
    "C14": 2,
    "C15": 3,
}


# ==============================================================================
# Upsampling and Mixed-Resolution Compositors
# ==============================================================================
def _upsample_to_finest_area(
    data_arrays,
):
  """Upsamples coarser input DataArrays onto the finest input AreaDefinition.

  Finds the input array with the finest attrs['area'] (largest number of
  pixels) and resamples every other input array onto that AreaDefinition using
  satpy.resample.base.resample_dataset with resampler='gradient_search'.

  Args:
      data_arrays: Sequence of input xarray.DataArrays with 'area' in attrs.

  Returns:
      List of xarray.DataArrays all aligned on the finest AreaDefinition.
  """
  areas = [arr.attrs.get("area") for arr in data_arrays]
  if any(area is None for area in areas):
    return list(data_arrays)

  target_area = max(areas, key=lambda a: a.size)

  upsampled_arrays: list[xr.DataArray] = []
  for arr in data_arrays:
    if arr.attrs["area"] == target_area:
      upsampled_arrays.append(arr)
    else:
      upsampled_arrays.append(
          satpy_resample_base.resample_dataset(
              arr, target_area, resampler="gradient_search"
          )
      )

  return upsampled_arrays


class MixedResolutionDifferenceCompositor(DifferenceCompositor):
  """Compositor computing the difference of two data arrays with mixed resolution.

  Upsamples coarser inputs onto the finer input's AreaDefinition using gradient
  search bilinear interpolation before differencing (A - B).
  """

  def __call__(
      self,
      projectables,
      nonprojectables = None,
      **attrs,
  ):
    """Computes the difference A - B after upsampling coarser inputs."""
    return super().__call__(
        _upsample_to_finest_area(projectables), nonprojectables, **attrs
    )


def _compute_poly_features(
    channels,
):
  """Generates the 19 polynomial terms for 3 input channels up to degree 3.

  Order matches ``sklearn.preprocessing.PolynomialFeatures(degree=3,
  include_bias=False)``:
  - Degree 1: x0, x1, x2 (3 terms)
  - Degree 2: x0^2, x0*x1, x0*x2, x1^2, x1*x2, x2^2 (6 terms)
  - Degree 3: x0^3, x0^2*x1, x0^2*x2, x0*x1^2, x0*x1*x2, x0*x2^2,
              x1^3, x1^2*x2, x1*x2^2, x2^3 (10 terms)

  Args:
      channels: Sequence of 3 dask arrays [ir_87, ir_105, ir_123].

  Returns:
      List of 19 dask arrays corresponding to the polynomial feature terms.
  """
  terms: list[da.Array] = []
  # Degree 1, 2, 3 combinations with replacement
  for degree in (1, 2, 3):
    for combo in itertools.combinations_with_replacement(channels, degree):
      term = functools.reduce(operator.mul, combo)
      terms.append(term)
  return terms


# ==============================================================================
# MtgToGoesSbafCompositor
# ==============================================================================
class MtgToGoesSbafCompositor(satpy_core.GenericCompositor):
  """Compositor applying polynomial SBAF from MTG FCI to GOES-R ABI bands.

  Transforms MTG FCI infrared channels [ir_87, ir_105, ir_123] to simulate
  a GOES-R ABI channel (C11, C13, C14, or C15) using a 3rd-order polynomial:
      y = intercept + sum_{i=1}^{19} coeff_i * term_i

  The 19 polynomial feature terms are all combinations with replacement of
  degrees 1, 2, 3 over the 3 input channels.
  """

  def __init__(self, name, goes_band, **kwargs):
    """Initializes the SBAF compositor.

    Args:
        name: Composite identifier.
        goes_band: Target GOES-R ABI band ('C11', 'C13', 'C14', or 'C15').
        **kwargs: Additional options stored in attrs.
    """
    if goes_band not in _GOES_BAND_NAME_TO_INDEX:
      raise ValueError(
          f"Unsupported GOES band: {goes_band}. Must be one of: "
          f"{list(_GOES_BAND_NAME_TO_INDEX.keys())}"
      )
    self.goes_band = goes_band
    self._band_index = _GOES_BAND_NAME_TO_INDEX[goes_band]
    super().__init__(name, **kwargs)

  def __call__(
      self,
      datasets,
      optional_datasets = None,
      **attrs,
  ):
    """Computes the simulated GOES ABI brightness temperature.

    Args:
        datasets: Sequence of 3 MTG DataArrays in order [ir_87, ir_105, ir_123].
        optional_datasets: Optional ancillary datasets (unused).
        **attrs: Attributes from YAML / DataID.

    Returns:
        xarray.DataArray of simulated GOES brightness temperature in Kelvin.
    """
    del optional_datasets
    if len(datasets) != 3:
      raise ValueError(
          "MtgToGoesSbafCompositor expects 3 datasets [ir_87, ir_105, ir_123], "
          f"got {len(datasets)}"
      )

    upsampled = _upsample_to_finest_area(datasets)
    matched_datasets = self.match_data_arrays(upsampled)
    # Upcast inputs to float64 before forming quadratic and cubic products so
    # float32 brightness temperatures (~200-320 K) do not lose precision when
    # T^3 reaches ~2.7e7.
    channel_dask_arrays = [
        da.asarray(ds.data).astype(np.float64) for ds in matched_datasets
    ]

    terms = _compute_poly_features(channel_dask_arrays)
    coeffs = _MTG_TO_GOES_COEFFS[self._band_index]
    intercept = _MTG_TO_GOES_INTERCEPTS[self._band_index]

    # Linear combination: intercept + sum(c_i * term_i)
    result = da.full_like(terms[0], intercept, dtype=np.float64)
    for c, term in zip(coeffs, terms):
      result = result + c * term

    output_attrs = satpy_core.combine_metadata(*matched_datasets)
    output_attrs.update(self.attrs)
    output_attrs.update(attrs)
    output_attrs["units"] = "K"
    output_attrs["standard_name"] = "toa_brightness_temperature"
    output_attrs["goes_band"] = self.goes_band

    ref_ds = matched_datasets[0]
    return xr.DataArray(
        data=result,
        dims=ref_ds.dims,
        coords=ref_ds.coords,
        attrs=output_attrs,
    )


# ==============================================================================
# ReflectanceToRgbChannelModifier
# ==============================================================================
class ReflectanceToRgbChannelModifier(ModifierBase):
  """Modifier converting reflectance % to normalized, sharpened, inverted RGB channel.

  Processing pipeline:
  1. Convert reflectance from percentage [0, 100] to fraction [0, 1].
  2. Normalize to bounds [lo, hi] and clip to [0, 1].
  3. Apply gamma correction: y = clip(y ** (1 / gamma), 0, 1).
  4. Sharpen with a 3x3 Laplacian-style kernel: [[0,-1,0],[-1,5,-1],[0,-1,0]]
     using map_overlap(depth=1, boundary='reflect') for dask arrays.
  5. Invert: 1 - sharpen(...).

  Running as a single-band modifier at load time ensures that sharpening
  operates at native sensor resolution before spatial resampling.
  """

  def __init__(
      self,
      bounds,
      gamma,
      **kwargs,
  ):
    """Initializes the reflectance RGB channel modifier.

    Args:
        bounds: Low and high reflectance bounds (lo, hi) in fraction [0, 1].
        gamma: Gamma correction exponent.
        **kwargs: Additional options stored in attrs.
    """
    self.bounds = (float(bounds[0]), float(bounds[1]))
    self.gamma = float(gamma)
    super().__init__(**kwargs)

  def __call__(
      self,
      datasets,
      optional_datasets = None,
      **info,
  ):
    """Modifies the input reflectance dataset.

    Args:
        datasets: Input DataArrays; datasets[0] is the reflectance array.
        optional_datasets: Optional ancillary datasets.
        **info: Additional metadata.

    Returns:
        Modified xarray.DataArray representing the RGB channel in [0, 1].
    """
    del info
    del optional_datasets
    input_data_array = datasets[0]
    data = da.asarray(input_data_array.data)

    # 1. Convert reflectance from % to fraction
    fraction = data / 100.0

    # 2. Normalize to bounds and clip
    low_bound, high_bound = self.bounds
    normalized = ((fraction - low_bound) / (high_bound - low_bound)).clip(
        0.0, 1.0
    )

    # 3. Apply gamma exponent
    if self.gamma != 1.0:
      inverse_gamma = 1.0 / self.gamma
      normalized = (normalized**inverse_gamma).clip(0.0, 1.0)

    # 4. Sharpen with 3x3 Laplacian-style kernel
    kernel = np.array(
        [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]],
        dtype=float,
    )
    sharpened = normalized.map_overlap(
        lambda chunk: scipy.ndimage.convolve(chunk, kernel, mode="reflect"),
        depth=1,
        boundary="reflect",
        dtype=normalized.dtype,
    ).clip(0.0, 1.0)

    # 5. Invert signal
    inverted = 1.0 - sharpened

    output_attrs = input_data_array.attrs.copy()
    output_attrs["units"] = "1"
    output_attrs["standard_name"] = "image_ready"
    output_data_array = xr.DataArray(
        data=inverted,
        dims=input_data_array.dims,
        coords=input_data_array.coords,
        attrs=output_attrs,
    )
    self.apply_modifier_info(input_data_array, output_data_array)
    return output_data_array


# ==============================================================================
# BrightenedCrossfadeCompositor
# ==============================================================================
class BrightenedCrossfadeCompositor(satpy_core.GenericCompositor):
  """Compositor performing channel-brightened cross-fade between day and night RGBs.

  Each RGB channel is multiplied by its brightness coefficient and clipped
  to [0, 1], then blended with weighting:
      crossfade = (1 - w) * clip(b * night) + w * clip(b * day)
  """

  def __init__(
      self,
      name,
      daytime_weight,
      brightness,
      **kwargs,
  ):
    """Initializes the brightened crossfade compositor.

    Args:
        name: Composite identifier.
        daytime_weight: Daytime image weight w in [0, 1].
        brightness: Per-channel (R, G, B) multipliers applied to both images.
        **kwargs: Additional options stored in attrs.
    """
    self.daytime_weight = float(daytime_weight)
    self.brightness = tuple(float(b) for b in brightness)
    super().__init__(name, **kwargs)

  def __call__(
      self,
      datasets,
      optional_datasets = None,
      **attrs,
  ):
    """Generates the crossfaded RGB composite.

    Args:
        datasets: Sequence of two RGB DataArrays: [day_image, night_image].
        optional_datasets: Optional ancillary datasets.
        **attrs: Additional attributes.

    Returns:
        Crossfaded xarray.DataArray with RGB bands in [0, 1].
    """
    del optional_datasets
    if len(datasets) != 2:
      raise ValueError(
          "BrightenedCrossfadeCompositor expects 2 datasets [day, night], "
          f"got {len(datasets)}"
      )

    matched_datasets = self.match_data_arrays(datasets)
    day_image = satpy_core.enhance2dataset(matched_datasets[0])
    night_image = satpy_core.enhance2dataset(matched_datasets[1])

    # Ensure matching band coordinates
    day_image = satpy_core.add_bands(day_image, night_image["bands"])
    night_image = satpy_core.add_bands(night_image, day_image["bands"])

    brightness_data_array = xr.DataArray(
        np.array(self.brightness, dtype=day_image.dtype),
        dims=["bands"],
        coords={"bands": day_image.coords["bands"]},
    )

    brightened_day = (day_image * brightness_data_array).clip(0.0, 1.0)
    brightened_night = (night_image * brightness_data_array).clip(0.0, 1.0)

    crossfaded = (
        (1.0 - self.daytime_weight) * brightened_night
        + self.daytime_weight * brightened_day
    ).clip(0.0, 1.0)

    output_attrs = satpy_core.combine_metadata(day_image, night_image)
    output_attrs.update(self.attrs)
    output_attrs.update(attrs)
    output_attrs["mode"] = "RGB"

    return xr.DataArray(
        data=crossfaded.data,
        dims=crossfaded.dims,
        coords=crossfaded.coords,
        attrs=output_attrs,
    )
