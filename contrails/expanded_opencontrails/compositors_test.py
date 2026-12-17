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

"""Tests for custom Satpy FCI compositors, modifiers, and configs."""

import os
import sys

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
  sys.path.insert(0, _CURRENT_DIR)

# pylint: disable=g-import-not-at-top,g-bad-import-order
import unittest

from contrails import expanded_opencontrails
from contrails.expanded_opencontrails.compositors import _MTG_TO_GOES_COEFFS
from contrails.expanded_opencontrails.compositors import _MTG_TO_GOES_INTERCEPTS
from contrails.expanded_opencontrails.compositors import _upsample_to_finest_area
from contrails.expanded_opencontrails.compositors import BrightenedCrossfadeCompositor
from contrails.expanded_opencontrails.compositors import MixedResolutionDifferenceCompositor
from contrails.expanded_opencontrails.compositors import MtgToGoesSbafCompositor
from contrails.expanded_opencontrails.compositors import ReflectanceToRgbChannelModifier
import dask.array as da
import numpy as np
from pyresample.area_config import create_area_def
import pyresample.geometry
import satpy
from satpy.composites.config_loader import load_compositor_configs_for_sensors
import scipy.ndimage
import sklearn.preprocessing
import xarray as xr

# pylint: enable=g-import-not-at-top,g-bad-import-order


def _ref_normalize_for_rgb(
    signal,
    bounds,
    gamma = 1.0,
):
  """Reference RGB channel normalization matching the labeling pipeline."""
  start, end = bounds
  normalized = np.clip((signal - start) / (end - start), 0.0, 1.0)
  if gamma != 1.0:
    normalized = np.clip(normalized ** (1.0 / gamma), 0.0, 1.0)
  return normalized


def _ref_sharpen(signal):
  """Reference 3x3 Laplacian sharpening matching the labeling pipeline."""
  kernel = np.array(
      [[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]], dtype=float
  )
  sharpened = scipy.ndimage.convolve(signal, kernel, mode="reflect")
  return np.clip(sharpened, 0.0, 1.0)


class CompositorsTest(unittest.TestCase):
  """Unit tests for MTG FCI contrail compositors, modifiers, and configs."""

  def test_sbaf_compositor_equals_sklearn_reference_and_propagates_nan(self):
    """Tests that MtgToGoesSbafCompositor matches sklearn polynomial reference."""
    np.random.seed(42)
    height, width = 16, 20

    # Generate random brightness temperatures in range 220 - 310 K
    ir_87_np = np.random.uniform(220.0, 310.0, size=(height, width))
    ir_105_np = np.random.uniform(220.0, 310.0, size=(height, width))
    ir_123_np = np.random.uniform(220.0, 310.0, size=(height, width))

    # Insert NaNs at specific locations to verify NaN propagation
    ir_87_np[2, 3] = np.nan
    ir_105_np[5, 7] = np.nan
    ir_123_np[10, 12] = np.nan
    # Simultaneous NaN across channels
    ir_87_np[8, 8] = np.nan
    ir_105_np[8, 8] = np.nan

    # Compute sklearn PolynomialFeatures reference
    x_stacked = np.stack(
        [ir_87_np.ravel(), ir_105_np.ravel(), ir_123_np.ravel()],
        axis=-1,
    )
    nan_mask = np.isnan(x_stacked).any(axis=-1)
    x_clean = np.nan_to_num(x_stacked, nan=0.0)

    poly = sklearn.preprocessing.PolynomialFeatures(
        degree=3,
        interaction_only=False,
        include_bias=False,
    )
    features = poly.fit_transform(x_clean)
    # Expected shape: (height * width, 4)
    expected_all = (
        _MTG_TO_GOES_COEFFS @ features.T
        + _MTG_TO_GOES_INTERCEPTS[:, np.newaxis]
    ).T
    expected_all[nan_mask, :] = np.nan

    ir_87_da = xr.DataArray(ir_87_np, dims=["y", "x"])
    ir_105_da = xr.DataArray(ir_105_np, dims=["y", "x"])
    ir_123_da = xr.DataArray(ir_123_np, dims=["y", "x"])

    test_bands = [
        ("C11", 0),
        ("C13", 1),
        ("C14", 2),
        ("C15", 3),
    ]

    for goes_band, band_index in test_bands:
      compositor = MtgToGoesSbafCompositor(
          name=f"test_sbaf_{goes_band}",
          goes_band=goes_band,
      )
      # 1. Test numpy-backed execution
      result_da = compositor([ir_87_da, ir_105_da, ir_123_da])
      expected_band = expected_all[:, band_index].reshape(height, width)

      np.testing.assert_allclose(
          result_da.values,
          expected_band,
          equal_nan=True,
          rtol=1e-7,
          atol=1e-7,
      )
      self.assertTrue(np.isnan(result_da.values[2, 3]))
      self.assertTrue(np.isnan(result_da.values[5, 7]))
      self.assertTrue(np.isnan(result_da.values[10, 12]))
      self.assertTrue(np.isnan(result_da.values[8, 8]))

      # 2. Test dask-backed execution with chunks
      ir_87_chunked = ir_87_da.chunk({"y": 4, "x": 5})
      ir_105_chunked = ir_105_da.chunk({"y": 4, "x": 5})
      ir_123_chunked = ir_123_da.chunk({"y": 4, "x": 5})

      dask_result = compositor([ir_87_chunked, ir_105_chunked, ir_123_chunked])
      self.assertIsInstance(dask_result.data, da.Array)
      np.testing.assert_allclose(
          dask_result.values,
          expected_band,
          equal_nan=True,
          rtol=1e-7,
          atol=1e-7,
      )

  def test_sbaf_compositor_upcasts_float32_inputs_to_float64(self):
    """Tests that float32 brightness temperatures evaluate cubic terms in float64."""
    rng = np.random.default_rng(7)
    height, width = 12, 16
    ir_87_f32 = rng.uniform(220.0, 310.0, size=(height, width)).astype(
        np.float32
    )
    ir_105_f32 = rng.uniform(220.0, 310.0, size=(height, width)).astype(
        np.float32
    )
    ir_123_f32 = rng.uniform(220.0, 310.0, size=(height, width)).astype(
        np.float32
    )

    # Evaluate reference in float64 from the exact float32 input values.
    x_f64 = np.stack(
        [
            ir_87_f32.astype(np.float64).ravel(),
            ir_105_f32.astype(np.float64).ravel(),
            ir_123_f32.astype(np.float64).ravel(),
        ],
        axis=-1,
    )
    poly = sklearn.preprocessing.PolynomialFeatures(
        degree=3,
        interaction_only=False,
        include_bias=False,
    )
    features = poly.fit_transform(x_f64)
    expected_all = (
        _MTG_TO_GOES_COEFFS @ features.T
        + _MTG_TO_GOES_INTERCEPTS[:, np.newaxis]
    ).T

    ir_87_da = xr.DataArray(ir_87_f32, dims=["y", "x"]).chunk({"y": 6, "x": 8})
    ir_105_da = xr.DataArray(ir_105_f32, dims=["y", "x"]).chunk(
        {"y": 6, "x": 8}
    )
    ir_123_da = xr.DataArray(ir_123_f32, dims=["y", "x"]).chunk(
        {"y": 6, "x": 8}
    )

    for goes_band, band_index in (
        ("C11", 0),
        ("C13", 1),
        ("C14", 2),
        ("C15", 3),
    ):
      compositor = MtgToGoesSbafCompositor(
          name=f"test_sbaf_f32_{goes_band}",
          goes_band=goes_band,
      )
      result_da = compositor([ir_87_da, ir_105_da, ir_123_da])
      self.assertEqual(result_da.dtype, np.float64)
      expected_band = expected_all[:, band_index].reshape(height, width)
      # Tight tolerance catches float32 cubing quantization noise (~0.01-0.06K).
      np.testing.assert_allclose(
          result_da.values,
          expected_band,
          rtol=1e-12,
          atol=1e-9,
      )

  def test_reflectance_modifier_matches_numpy_scipy_reference_and_dask_chunks(
      self,
  ):
    """Tests ReflectanceToRgbChannelModifier against reference and across dask chunk borders."""
    np.random.seed(123)
    height, width = 40, 50

    # Reflectances in percent [0, 100]
    reflectance_data = np.random.uniform(0.0, 100.0, size=(height, width))
    bounds = (0.0, 0.6)
    gamma = 2.5

    # Compute reference: 1 - sharpen(normalize_for_rgb(x / 100, bounds, gamma))
    ref_fraction = reflectance_data / 100.0
    ref_normalized = _ref_normalize_for_rgb(
        ref_fraction, bounds=bounds, gamma=gamma
    )
    ref_sharpened = _ref_sharpen(ref_normalized)
    expected_output = 1.0 - ref_sharpened

    modifier = ReflectanceToRgbChannelModifier(
        name="test_daytime_modifier",
        bounds=bounds,
        gamma=gamma,
    )

    # 1. Test numpy-backed DataArray
    input_numpy = xr.DataArray(
        reflectance_data,
        dims=["y", "x"],
        attrs={"units": "%", "name": "nir_22"},
    )
    numpy_result = modifier([input_numpy])

    np.testing.assert_allclose(
        numpy_result.values,
        expected_output,
        rtol=1e-7,
        atol=1e-7,
    )
    self.assertEqual(numpy_result.attrs["units"], "1")

    # 2. Test dask-backed multi-chunk DataArray
    # Using 10x10 chunks across 40x50 grid tests multiple internal chunk borders
    input_dask = input_numpy.chunk({"y": 10, "x": 10})
    dask_result = modifier([input_dask])

    self.assertIsInstance(dask_result.data, da.Array)
    dask_computed = dask_result.values

    # The dask result must match the numpy one exactly across chunk borders
    np.testing.assert_allclose(
        dask_computed,
        numpy_result.values,
        rtol=1e-7,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        dask_computed,
        expected_output,
        rtol=1e-7,
        atol=1e-7,
    )

  def test_brightened_crossfade_compositor_formula(self):
    """Tests BrightenedCrossfadeCompositor weighting and brightness formulas."""
    np.random.seed(999)
    bands = ["R", "G", "B"]
    height, width = 8, 8

    day_data = np.random.uniform(0.1, 0.9, size=(3, height, width))
    night_data = np.random.uniform(0.1, 0.9, size=(3, height, width))
    brightness = (1.5, 1.0, 1.0)
    daytime_weight = 0.5

    # Reference calculation
    b = np.array(brightness)[:, np.newaxis, np.newaxis]
    bright_night = np.clip(b * night_data, 0.0, 1.0)
    bright_day = np.clip(b * day_data, 0.0, 1.0)
    expected_crossfade = np.clip(
        (1.0 - daytime_weight) * bright_night + daytime_weight * bright_day,
        0.0,
        1.0,
    )

    day_da = xr.DataArray(
        day_data,
        dims=["bands", "y", "x"],
        coords={"bands": bands},
        attrs={"standard_name": "image_ready"},
    )
    night_da = xr.DataArray(
        night_data,
        dims=["bands", "y", "x"],
        coords={"bands": bands},
        attrs={"standard_name": "image_ready"},
    )

    compositor = BrightenedCrossfadeCompositor(
        name="test_crossfade",
        daytime_weight=daytime_weight,
        brightness=brightness,
    )
    result = compositor([day_da, night_da])

    self.assertEqual(result.attrs["mode"], "RGB")
    np.testing.assert_allclose(
        result.values,
        expected_crossfade,
        rtol=1e-7,
        atol=1e-7,
    )

  def test_yaml_config_loader_registers_all_public_composites_and_modifiers(
      self,
  ):
    """Tests loading fci.yaml and abi.yaml via satpy config loader."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
      sys.path.insert(0, current_dir)

    expanded_opencontrails.register()

    comps, mods = load_compositor_configs_for_sensors(["fci", "abi", "ahi"])

    # 1. Verify FCI registrations
    self.assertIn("fci", comps)
    fci_comps = comps["fci"]
    registered_fci_names = set()
    for comp_id in fci_comps.keys():
      if isinstance(comp_id, dict):
        registered_fci_names.add(comp_id.get("name"))
      elif hasattr(comp_id, "name"):
        registered_fci_names.add(comp_id.name)
      else:
        registered_fci_names.add(str(comp_id))

    required_fci_composites = {
        "ash_rgb",
        "mtg_ash_rgb",
        "daytime_ash_rgb",
        "mtg_ash_daytime_blend_rgb",
    }
    self.assertTrue(
        required_fci_composites.issubset(registered_fci_names),
        f"Missing required FCI composites. Found: {registered_fci_names}",
    )
    sbaf_helpers = {
        "_mtg_goes_sbaf_c11_hr",
        "_mtg_goes_sbaf_c14_hr",
        "_mtg_goes_sbaf_c14_sd",
        "_mtg_goes_sbaf_c15_sd",
        "_mtg_ash_daytime_crossfade_rgb",
    }
    self.assertTrue(
        sbaf_helpers.issubset(registered_fci_names),
        f"Missing SBAF helper composites. Found: {registered_fci_names}",
    )

    # 2. Verify ABI registrations
    self.assertIn("abi", comps)
    abi_comps = comps["abi"]
    registered_abi_names = set()
    for comp_id in abi_comps.keys():
      if isinstance(comp_id, dict):
        registered_abi_names.add(comp_id.get("name"))
      elif hasattr(comp_id, "name"):
        registered_abi_names.add(comp_id.name)
      else:
        registered_abi_names.add(str(comp_id))

    required_abi_composites = {
        "ash_rgb",
        "daytime_ash_rgb",
        "ash_daytime_blend_rgb",
    }
    self.assertTrue(
        required_abi_composites.issubset(registered_abi_names),
        f"Missing required ABI composites. Found: {registered_abi_names}",
    )
    abi_helpers = {
        "_ash_daytime_crossfade_rgb",
    }
    self.assertTrue(
        abi_helpers.issubset(registered_abi_names),
        f"Missing ABI helper composites. Found: {registered_abi_names}",
    )

    # 3. Verify shared modifiers registered for both FCI and ABI from visir.yaml
    required_modifiers = {
        "sunz_corrected_uncapped",
        "daytime_ash_rgb_red",
        "daytime_ash_rgb_green",
        "daytime_ash_rgb_blue",
    }
    self.assertIn("fci", mods)
    self.assertTrue(
        required_modifiers.issubset(set(mods["fci"].keys())),
        f"Missing required modifiers in FCI. Found: {set(mods['fci'].keys())}",
    )
    self.assertIn("abi", mods)
    self.assertTrue(
        required_modifiers.issubset(set(mods["abi"].keys())),
        f"Missing required modifiers in ABI. Found: {set(mods['abi'].keys())}",
    )

    # 4. Verify AHI registrations (ash_rgb only)
    self.assertIn("ahi", comps)
    ahi_comps = comps["ahi"]
    registered_ahi_names = set()
    for comp_id in ahi_comps.keys():
      if isinstance(comp_id, dict):
        registered_ahi_names.add(comp_id.get("name"))
      elif hasattr(comp_id, "name"):
        registered_ahi_names.add(comp_id.name)
      else:
        registered_ahi_names.add(str(comp_id))
    self.assertIn("ash_rgb", registered_ahi_names)

  def test_ahi_ash_rgb_prerequisites_resolve_to_b15_b14_b11_at_2000m(self):
    """Tests that AHI ash_rgb prerequisites resolve to B15, B14, B11 at 2000 m."""
    expanded_opencontrails.register()

    comps, _ = load_compositor_configs_for_sensors(["ahi"])
    ahi_comps = comps["ahi"]

    def _get_comp_by_name(comp_name):
      for k, c in ahi_comps.items():
        name = (
            k.get("name") if isinstance(k, dict) else getattr(k, "name", None)
        )
        if name == comp_name:
          return c
      return None

    ash_rgb_comp = _get_comp_by_name("ash_rgb")
    self.assertIsNotNone(ash_rgb_comp, "ash_rgb not found in ahi_comps")
    prereqs = ash_rgb_comp.attrs["prerequisites"]
    self.assertEqual(len(prereqs), 3)

    # Red: Difference B15 - B14 at 2000 m brightness_temperature
    dep0_comp = _get_comp_by_name(prereqs[0]["name"])
    self.assertIsNotNone(dep0_comp)
    dep0_prereqs = dep0_comp.attrs["prerequisites"]
    self.assertEqual(len(dep0_prereqs), 2)
    self.assertEqual(dep0_prereqs[0]["name"], "B15")
    self.assertEqual(dep0_prereqs[0]["resolution"], 2000)
    self.assertEqual(dep0_prereqs[0]["calibration"], "brightness_temperature")
    self.assertEqual(dep0_prereqs[1]["name"], "B14")
    self.assertEqual(dep0_prereqs[1]["resolution"], 2000)
    self.assertEqual(dep0_prereqs[1]["calibration"], "brightness_temperature")

    # Green: Difference B14 - B11 at 2000 m brightness_temperature
    dep1_comp = _get_comp_by_name(prereqs[1]["name"])
    self.assertIsNotNone(dep1_comp)
    dep1_prereqs = dep1_comp.attrs["prerequisites"]
    self.assertEqual(len(dep1_prereqs), 2)
    self.assertEqual(dep1_prereqs[0]["name"], "B14")
    self.assertEqual(dep1_prereqs[0]["resolution"], 2000)
    self.assertEqual(dep1_prereqs[0]["calibration"], "brightness_temperature")
    self.assertEqual(dep1_prereqs[1]["name"], "B11")
    self.assertEqual(dep1_prereqs[1]["resolution"], 2000)
    self.assertEqual(dep1_prereqs[1]["calibration"], "brightness_temperature")

    # Blue: B14 at 2000 m brightness_temperature
    self.assertEqual(prereqs[2]["name"], "B14")
    self.assertEqual(prereqs[2]["resolution"], 2000)
    self.assertEqual(prereqs[2]["calibration"], "brightness_temperature")

  def test_abi_ash_rgb_prerequisites_resolve_to_c15_c14_c11_at_2000m(self):
    """Tests that ABI ash_rgb prerequisites resolve to C15, C14, C11 at 2000 m."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
      sys.path.insert(0, current_dir)

    expanded_opencontrails.register()

    comps, _ = load_compositor_configs_for_sensors(["abi"])
    abi_comps = comps["abi"]

    # Locate ash_rgb compositor
    ash_rgb_key = None
    for k in abi_comps.keys():
      name = k.get("name") if isinstance(k, dict) else getattr(k, "name", None)
      if name == "ash_rgb":
        ash_rgb_key = k
        break
    self.assertIsNotNone(ash_rgb_key, "ash_rgb not found in abi_comps")
    ash_rgb_comp = abi_comps[ash_rgb_key]

    # Helper to resolve a prerequisite: DataQuery or inline composite.
    def _get_comp_by_name(comp_name):
      for k, c in abi_comps.items():
        name = (
            k.get("name") if isinstance(k, dict) else getattr(k, "name", None)
        )
        if name == comp_name:
          return c
      return None

    # ash_rgb has 3 prerequisites:
    # 0: red difference (C15 - C14)
    # 1: green difference (C14 - C11)
    # 2: blue channel (C14)
    prereqs = ash_rgb_comp.attrs["prerequisites"]
    self.assertEqual(len(prereqs), 3)

    # Check Prereq 0: Difference C15 - C14
    dep0_name = prereqs[0]["name"]
    dep0_comp = _get_comp_by_name(dep0_name)
    self.assertIsNotNone(dep0_comp, f"Subcomposite {dep0_name} not found")
    dep0_prereqs = dep0_comp.attrs["prerequisites"]
    self.assertEqual(len(dep0_prereqs), 2)
    self.assertEqual(dep0_prereqs[0]["name"], "C15")
    self.assertEqual(dep0_prereqs[0]["resolution"], 2000)
    self.assertEqual(dep0_prereqs[0]["calibration"], "brightness_temperature")
    self.assertEqual(dep0_prereqs[1]["name"], "C14")
    self.assertEqual(dep0_prereqs[1]["resolution"], 2000)
    self.assertEqual(dep0_prereqs[1]["calibration"], "brightness_temperature")

    # Check Prereq 1: Difference C14 - C11
    dep1_name = prereqs[1]["name"]
    dep1_comp = _get_comp_by_name(dep1_name)
    self.assertIsNotNone(dep1_comp, f"Subcomposite {dep1_name} not found")
    dep1_prereqs = dep1_comp.attrs["prerequisites"]
    self.assertEqual(len(dep1_prereqs), 2)
    self.assertEqual(dep1_prereqs[0]["name"], "C14")
    self.assertEqual(dep1_prereqs[0]["resolution"], 2000)
    self.assertEqual(dep1_prereqs[0]["calibration"], "brightness_temperature")
    self.assertEqual(dep1_prereqs[1]["name"], "C11")
    self.assertEqual(dep1_prereqs[1]["resolution"], 2000)
    self.assertEqual(dep1_prereqs[1]["calibration"], "brightness_temperature")

    # Check Prereq 2: C14
    self.assertEqual(prereqs[2]["name"], "C14")
    self.assertEqual(prereqs[2]["resolution"], 2000)
    self.assertEqual(prereqs[2]["calibration"], "brightness_temperature")

    # Check daytime_ash_rgb prerequisites for ABI
    daytime_ash_key = None
    for k in abi_comps.keys():
      name = k.get("name") if isinstance(k, dict) else getattr(k, "name", None)
      if name == "daytime_ash_rgb":
        daytime_ash_key = k
        break
    self.assertIsNotNone(
        daytime_ash_key, "daytime_ash_rgb not found in abi_comps"
    )
    daytime_comp = abi_comps[daytime_ash_key]
    d_prereqs = daytime_comp.attrs["prerequisites"]
    self.assertEqual(len(d_prereqs), 3)
    self.assertEqual(d_prereqs[0]["name"], "C06")
    self.assertEqual(d_prereqs[0]["resolution"], 2000)
    self.assertEqual(d_prereqs[0]["calibration"], "reflectance")
    self.assertEqual(
        tuple(d_prereqs[0]["modifiers"]),
        ("sunz_corrected_uncapped", "daytime_ash_rgb_red"),
    )
    self.assertEqual(d_prereqs[1]["name"], "C04")
    self.assertEqual(d_prereqs[1]["resolution"], 2000)
    self.assertEqual(d_prereqs[1]["calibration"], "reflectance")
    self.assertEqual(
        tuple(d_prereqs[1]["modifiers"]),
        ("sunz_corrected_uncapped", "daytime_ash_rgb_green"),
    )
    self.assertEqual(d_prereqs[2]["name"], "C02")
    self.assertEqual(d_prereqs[2]["resolution"], 500)
    self.assertEqual(d_prereqs[2]["calibration"], "reflectance")
    self.assertEqual(
        tuple(d_prereqs[2]["modifiers"]),
        ("sunz_corrected_uncapped", "daytime_ash_rgb_blue"),
    )

  def test_create_area_def(self):
    """Tests pyresample create_area_def without deprecated proj_id."""
    area_dict = {
        "area_id": "test_area",
        "description": "Test Area",
        "projection": "+proj=latlong +datum=WGS84",
        "width": 100,
        "height": 200,
        "area_extent": [-10.0, 30.0, 10.0, 50.0],
    }
    area_def = create_area_def(**area_dict)
    self.assertIsInstance(area_def, pyresample.geometry.AreaDefinition)
    self.assertEqual(area_def.area_id, "test_area")
    self.assertEqual(area_def.width, 100)
    self.assertEqual(area_def.height, 200)
    self.assertEqual(area_def.area_extent, (-10.0, 30.0, 10.0, 50.0))

  def test_contrails_satpy_register(self):
    """Tests that register() prepends etc to config_path."""
    etc_dir = expanded_opencontrails.register()
    self.assertTrue(os.path.isdir(etc_dir))
    self.assertEqual(satpy.config.get("config_path")[0], etc_dir)

  def test_upsample_to_finest_area_matches_direct_resampler(self):
    """Tests _upsample_to_finest_area against direct ResampleBlocksGradientSearchResampler."""
    proj_dict = {
        "proj": "geos",
        "h": 35786400.0,
        "lon_0": 0.0,
        "a": 6378137.0,
        "b": 6356752.3,
        "sweep": "y",
        "units": "m",
    }
    area_2km = pyresample.geometry.AreaDefinition(
        "geos_2km",
        "2km area",
        "geos",
        proj_dict,
        10,
        10,
        (-100000.0, -100000.0, 100000.0, 100000.0),
    )
    area_1km = pyresample.geometry.AreaDefinition(
        "geos_1km",
        "1km area",
        "geos",
        proj_dict,
        20,
        20,
        (-100000.0, -100000.0, 100000.0, 100000.0),
    )

    np.random.seed(123)
    data_2km = np.random.uniform(250.0, 300.0, size=(10, 10)).astype(np.float64)
    data_1km = np.random.uniform(250.0, 300.0, size=(20, 20)).astype(np.float64)

    da_2km = xr.DataArray(
        da.from_array(data_2km, chunks=(10, 10)),
        dims=["y", "x"],
        attrs={"area": area_2km, "name": "band_2km"},
    )
    da_1km = xr.DataArray(
        da.from_array(data_1km, chunks=(20, 20)),
        dims=["y", "x"],
        attrs={"area": area_1km, "name": "band_1km"},
    )

    upsampled = _upsample_to_finest_area([da_2km, da_1km])
    self.assertEqual(len(upsampled), 2)
    self.assertEqual(upsampled[0].shape, (20, 20))
    self.assertEqual(upsampled[1].shape, (20, 20))
    self.assertEqual(upsampled[0].attrs["area"], area_1km)
    self.assertEqual(upsampled[1].attrs["area"], area_1km)

    direct_resampler = (
        pyresample.gradient.ResampleBlocksGradientSearchResampler(
            area_2km, area_1km
        )
    )
    direct_resampler.precompute()
    expected_2km_upsampled = direct_resampler.resample(da_2km)

    np.testing.assert_allclose(
        upsampled[0].values,
        expected_2km_upsampled.values,
        rtol=1e-7,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        upsampled[1].values,
        data_1km,
        rtol=1e-7,
        atol=1e-7,
    )

  def test_mixed_resolution_difference_compositor(self):
    """Tests MixedResolutionDifferenceCompositor on mixed-resolution inputs."""
    proj_dict = {
        "proj": "geos",
        "h": 35786400.0,
        "lon_0": 0.0,
        "a": 6378137.0,
        "b": 6356752.3,
        "sweep": "y",
        "units": "m",
    }
    area_2km = pyresample.geometry.AreaDefinition(
        "geos_2km",
        "2km area",
        "geos",
        proj_dict,
        10,
        10,
        (-100000.0, -100000.0, 100000.0, 100000.0),
    )
    area_1km = pyresample.geometry.AreaDefinition(
        "geos_1km",
        "1km area",
        "geos",
        proj_dict,
        20,
        20,
        (-100000.0, -100000.0, 100000.0, 100000.0),
    )

    np.random.seed(456)
    data_1km = np.random.uniform(280.0, 300.0, size=(20, 20)).astype(np.float64)
    data_2km = np.random.uniform(260.0, 280.0, size=(10, 10)).astype(np.float64)

    da_1km = xr.DataArray(
        da.from_array(data_1km, chunks=(20, 20)),
        dims=["y", "x"],
        attrs={"area": area_1km, "name": "fine_band"},
    )
    da_2km = xr.DataArray(
        da.from_array(data_2km, chunks=(10, 10)),
        dims=["y", "x"],
        attrs={"area": area_2km, "name": "coarse_band"},
    )

    comp = MixedResolutionDifferenceCompositor(name="test_diff")
    diff = comp([da_1km, da_2km])

    self.assertEqual(diff.shape, (20, 20))
    self.assertEqual(diff.attrs["area"], area_1km)

    direct_resampler = (
        pyresample.gradient.ResampleBlocksGradientSearchResampler(
            area_2km, area_1km
        )
    )
    direct_resampler.precompute()
    expected_coarse_upsampled = direct_resampler.resample(da_2km).values
    expected_diff = data_1km - expected_coarse_upsampled

    np.testing.assert_allclose(
        diff.values,
        expected_diff,
        rtol=1e-7,
        atol=1e-7,
    )

  def test_ash_rgb_enhancement_bounds_for_abi_fci_and_ahi(self):
    """Verifies name-keyed ash_rgb and mtg_ash_rgb enhancements apply [-4,2]/[-4,5]/[243,303]."""
    from satpy.enhancements.enhancer import get_enhanced_image  # pylint: disable=g-import-not-at-top

    expanded_opencontrails.register()

    for scheme_name, sensor in (
        ("ash_rgb", "abi"),
        ("ash_rgb", "fci"),
        ("ash_rgb", "ahi"),
        ("mtg_ash_rgb", "fci"),
    ):
      # Create synthetic RGB data with bounds values:
      # bands: ['R', 'G', 'B']
      # min values: [-4.0, -4.0, 243.0] -> expected 0.0
      # max values: [ 2.0,  5.0, 303.0] -> expected 1.0
      # mid values: [-1.0,  0.5, 273.0] -> expected 0.5
      data = np.array(
          [
              [[-4.0, 2.0], [-1.0, 0.0]],  # R
              [[-4.0, 5.0], [0.5, 0.0]],  # G
              [[243.0, 303.0], [273.0, 250.0]],  # B
          ],
          dtype=np.float32,
      )

      da_rgb = xr.DataArray(
          data,
          dims=["bands", "y", "x"],
          coords={"bands": ["R", "G", "B"]},
          attrs={
              "name": scheme_name,
              "standard_name": "ash",
              "sensor": sensor,
          },
      )

      img = get_enhanced_image(da_rgb)
      enhanced_data = img.data.values

      # Check R channel: min=-4 maps to 0, max=2 maps to 1, mid=-1 maps to 0.5
      self.assertAlmostEqual(enhanced_data[0, 0, 0], 0.0, places=5)
      self.assertAlmostEqual(enhanced_data[0, 0, 1], 1.0, places=5)
      self.assertAlmostEqual(enhanced_data[0, 1, 0], 0.5, places=5)

      # Check G channel: min=-4 -> 0, max=5 -> 1, mid=0.5 -> 0.5
      self.assertAlmostEqual(enhanced_data[1, 0, 0], 0.0, places=5)
      self.assertAlmostEqual(enhanced_data[1, 0, 1], 1.0, places=5)
      self.assertAlmostEqual(enhanced_data[1, 1, 0], 0.5, places=5)

      # Check B channel: min=243 maps to 0, max=303 maps to 1, mid=273 -> 0.5
      self.assertAlmostEqual(enhanced_data[2, 0, 0], 0.0, places=5)
      self.assertAlmostEqual(enhanced_data[2, 0, 1], 1.0, places=5)
      self.assertAlmostEqual(enhanced_data[2, 1, 0], 0.5, places=5)


if __name__ == "__main__":
  unittest.main()
