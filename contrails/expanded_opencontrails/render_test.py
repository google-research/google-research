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

"""Unit tests for render.py contrail false color rendering library."""

from __future__ import annotations

import datetime
import logging
import os
import tempfile
import unittest
from unittest import mock
import warnings

import numpy as np
from PIL import Image
from pyresample.geometry import AreaDefinition
import xarray as xr

from contrails.expanded_opencontrails import render


def _make_equator_area():
  return AreaDefinition(
      area_id="test_area",
      description="test",
      proj_id="test",
      projection={"proj": "latlong"},
      width=5,
      height=4,
      area_extent=(-10, -10, 10, 10),
  )


def _make_mock_enhanced_image():
  dummy_data = np.arange(60, dtype=np.float32).reshape(3, 4, 5) / 60.0
  mock_enhanced_da = xr.DataArray(
      dummy_data,
      dims=["bands", "y", "x"],
      coords={"bands": ["R", "G", "B"]},
  )
  mock_enhanced_img = mock.MagicMock()
  mock_enhanced_img.data = mock_enhanced_da
  return mock_enhanced_img


class RenderTest(unittest.TestCase):
  """Tests for render_color_schemes execution and output formatting."""

  @mock.patch.object(render, "Scene")
  @mock.patch.object(render.satpy.enhancements.enhancer, "get_enhanced_image")
  def test_render_color_schemes_pipeline(
      self, mock_get_enhanced, mock_scene_cls
  ):
    """Verifies that render_color_schemes loads, resamples, and formats RGBs."""
    mock_scene = mock.MagicMock()
    mock_scene.start_time = datetime.datetime(2024, 3, 20, 12, 0, 0)
    mock_resampled = mock.MagicMock()
    mock_scene_cls.return_value = mock_scene
    mock_scene.resample.return_value = mock_resampled
    mock_get_enhanced.return_value = _make_mock_enhanced_image()
    mock_resampled.__getitem__.return_value = mock.MagicMock()

    area_def = _make_equator_area()

    rendered = render.render_color_schemes(
        filenames=["dummy1.nc", "dummy2.nc"],
        area_def=area_def,
        color_schemes=["ash_rgb", "daytime_ash_rgb"],
        reader="fci_l1c_nc",
    )

    # Verify calls
    mock_scene_cls.assert_called_once_with(
        filenames=["dummy1.nc", "dummy2.nc"], reader="fci_l1c_nc"
    )
    mock_scene.load.assert_called_once_with(["ash_rgb", "daytime_ash_rgb"])
    mock_scene.resample.assert_called_once_with(
        area_def, resampler="gradient_search"
    )

    # Verify output dictionary
    self.assertIn("ash_rgb", rendered)
    self.assertIn("daytime_ash_rgb", rendered)
    self.assertEqual(rendered["ash_rgb"].shape, (4, 5, 3))
    self.assertEqual(rendered["daytime_ash_rgb"].shape, (4, 5, 3))
    self.assertTrue(np.all(rendered["ash_rgb"] >= 0.0))
    self.assertTrue(np.all(rendered["ash_rgb"] <= 1.0))

  @mock.patch.object(render, "Scene")
  @mock.patch.object(render.satpy.enhancements.enhancer, "get_enhanced_image")
  def test_suppresses_satpy_load_deferral_warning_only(
      self, mock_get_enhanced, mock_scene_cls
  ):
    """Verifies deferral warning is suppressed only during load, not resample."""
    satpy_logger = logging.getLogger("satpy.scene")
    initial_filter_count = len(satpy_logger.filters)
    mock_scene = mock.MagicMock()
    mock_scene.start_time = datetime.datetime(2024, 3, 20, 12, 0, 0)
    mock_resampled = mock.MagicMock()
    mock_scene_cls.return_value = mock_scene
    mock_get_enhanced.return_value = _make_mock_enhanced_image()
    mock_resampled.__getitem__.return_value = mock.MagicMock()

    def _fake_load(schemes):
      del schemes
      satpy_logger.warning(
          "The following datasets were not created and may require resampling "
          "to be generated: DataID(name='daytime_ash_rgb')"
      )
      satpy_logger.warning("Other unexpected load warning")

    def _fake_resample(area_def, resampler):
      del area_def, resampler
      satpy_logger.warning(
          "The following datasets were not created and may require resampling "
          "to be generated: DataID(name='post_resample_missing')"
      )
      return mock_resampled

    mock_scene.load.side_effect = _fake_load
    mock_scene.resample.side_effect = _fake_resample

    with self.assertLogs("satpy.scene", level="WARNING") as captured:
      render.render_color_schemes(
          filenames=["dummy.nc"],
          area_def=_make_equator_area(),
          color_schemes=["daytime_ash_rgb"],
          reader="abi_l1b",
      )

    # Load deferral warning is filtered out; other load warnings and any
    # post-resample warnings still surface, and the filter is removed cleanly.
    self.assertEqual(len(captured.output), 2)
    self.assertIn("Other unexpected load warning", captured.output[0])
    self.assertIn("post_resample_missing", captured.output[1])
    self.assertEqual(len(satpy_logger.filters), initial_filter_count)

    # Filter is also removed if scene.load raises.
    mock_scene.load.side_effect = KeyError("missing band")
    with self.assertRaises(KeyError):
      render.render_color_schemes(
          filenames=["dummy.nc"],
          area_def=_make_equator_area(),
          color_schemes=["daytime_ash_rgb"],
          reader="abi_l1b",
      )
    self.assertEqual(len(satpy_logger.filters), initial_filter_count)

  @mock.patch.object(render, "Scene")
  @mock.patch.object(render.satpy.enhancements.enhancer, "get_enhanced_image")
  def test_warns_when_daytime_ash_requested_on_nighttime_scene(
      self, mock_get_enhanced, mock_scene_cls
  ):
    """Verifies explicit daytime_ash_rgb logs a clear warning at night."""
    mock_scene = mock.MagicMock()
    mock_resampled = mock.MagicMock()
    mock_scene_cls.return_value = mock_scene
    mock_scene.resample.return_value = mock_resampled
    mock_get_enhanced.return_value = _make_mock_enhanced_image()
    mock_resampled.__getitem__.return_value = mock.MagicMock()

    area_def = _make_equator_area()

    # Midnight UTC at prime meridian equator -> nighttime (SZA ~170-180 deg)
    mock_scene.start_time = datetime.datetime(2024, 3, 20, 0, 0, 0)
    with self.assertLogs(render.__name__, level="WARNING") as captured:
      rendered = render.render_color_schemes(
          filenames=["dummy.nc"],
          area_def=area_def,
          color_schemes=["daytime_ash_rgb"],
          reader="abi_l1b",
      )
    self.assertIn("daytime_ash_rgb", rendered)
    self.assertTrue(
        any(
            "nighttime scene" in msg and "daytime_ash_rgb" in msg
            for msg in captured.output
        )
    )

    # IR-only request at night produces no warning.
    with self.assertNoLogs(render.__name__, level="WARNING"):
      render.render_color_schemes(
          filenames=["dummy.nc"],
          area_def=area_def,
          color_schemes=["ash_rgb"],
          reader="abi_l1b",
      )

    # Daytime request produces no warning.
    mock_scene.start_time = datetime.datetime(2024, 3, 20, 12, 0, 0)
    with self.assertNoLogs(render.__name__, level="WARNING"):
      render.render_color_schemes(
          filenames=["dummy.nc"],
          area_def=area_def,
          color_schemes=["daytime_ash_rgb"],
          reader="abi_l1b",
      )

  def test_render_landsat_false_color_day_night_and_nodata(self):
    """Verifies Landsat calibration, downsampling, CLAHE, night mode, and nodata."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      mtl_path = os.path.join(tmp_dir, "scene_MTL.txt")
      with open(mtl_path, "w", encoding="utf-8") as mtl_file:
        mtl_file.write(
            "RADIANCE_MULT_BAND_10 = 3.3420E-04\n"
            "RADIANCE_ADD_BAND_10 = 0.10000\n"
            "K1_CONSTANT_BAND_10 = 774.8853\n"
            "K2_CONSTANT_BAND_10 = 1321.0789\n"
            "RADIANCE_MULT_BAND_11 = 3.3420E-04\n"
            "RADIANCE_ADD_BAND_11 = 0.10000\n"
            "K1_CONSTANT_BAND_11 = 480.8883\n"
            "K2_CONSTANT_BAND_11 = 1201.1442\n"
            "REFLECTANCE_MULT_BAND_9 = 2.0000E-05\n"
            "REFLECTANCE_ADD_BAND_9 = -0.100000\n"
        )

      # Create a 64x64 synthetic Landsat scene with a nodata (0) corner border
      # and a smooth gradient across valid pixels.
      height, width = 64, 64
      y_grad = np.linspace(0.0, 1.0, height)[:, np.newaxis]
      x_grad = np.linspace(0.0, 1.0, width)[np.newaxis, :]
      b10 = (23000 + 4000 * y_grad + 1000 * x_grad).astype(np.uint16)
      b11 = (21000 + 3500 * y_grad + 1200 * x_grad).astype(np.uint16)
      b9 = (5200 + 2000 * y_grad + 4000 * x_grad).astype(np.uint16)

      # Simulate tilted swath nodata border in top-left corner.
      for band_arr in (b9, b10, b11):
        band_arr[:8, :8] = 0

      # Write LZW-compressed 16-bit TIFFs matching real USGS Landsat GeoTIFFs.
      band_paths = {}
      for name, arr in (("B9", b9), ("B10", b10), ("B11", b11)):
        path = os.path.join(tmp_dir, f"scene_{name}.TIF")
        Image.fromarray(arr).save(path, compression="tiff_lzw")
        band_paths[name] = path

      # Daytime rendering with downsample_factor=2 emits no RuntimeWarnings,
      # produces [0, 1] RGB of shape (32, 32, 3), and keeps nodata black.
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rgb_day = render.render_landsat_false_color(
            mtl_path=mtl_path,
            band_paths=band_paths,
            downsample_factor=2,
            night=False,
        )
      runtime_warnings = [
          w for w in caught if issubclass(w.category, RuntimeWarning)
      ]
      self.assertEqual(runtime_warnings, [])
      self.assertEqual(rgb_day.shape, (32, 32, 3))
      self.assertTrue(np.all(np.isfinite(rgb_day)))
      self.assertTrue(np.all(rgb_day >= 0.0) and np.all(rgb_day <= 1.0))
      np.testing.assert_array_equal(rgb_day[:4, :4, :], 0.0)
      self.assertGreater(float(rgb_day[16, 16, 1]), 0.0)

      # Nighttime rendering requires only B10/B11 and zeroes the green channel.
      rgb_night = render.render_landsat_false_color(
          mtl_path=mtl_path,
          band_paths={"B10": band_paths["B10"], "B11": band_paths["B11"]},
          downsample_factor=2,
          night=True,
      )
      self.assertEqual(rgb_night.shape, (32, 32, 3))
      np.testing.assert_array_equal(rgb_night[:, :, 1], 0.0)
      np.testing.assert_array_equal(rgb_night[:4, :4, :], 0.0)

      # Missing B9 in daytime mode and invalid downsample_factor raise.
      with self.assertRaises(KeyError):
        render.render_landsat_false_color(
            mtl_path=mtl_path,
            band_paths={"B10": band_paths["B10"], "B11": band_paths["B11"]},
            night=False,
        )
      with self.assertRaisesRegex(ValueError, "downsample_factor"):
        render.render_landsat_false_color(
            mtl_path=mtl_path, band_paths=band_paths, downsample_factor=0
        )

  def test_read_and_downsample_landsat_band_partial_nodata_and_pixel_limit(
      self,
  ):
    """Verifies partial-block nodata masking and bounded Pillow pixel limit."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      tif_path = os.path.join(tmp_dir, "band.TIF")
      # 4x4 raster covering all four 2x2 block cases:
      # top-left: all nodata 0 -> NaN
      # top-right: half nodata, half valid -> mean of valid pixels only
      # bottom-left: single valid pixel -> that pixel's value
      # bottom-right: all valid pixels -> standard block mean
      band = np.array(
          [
              [0, 0, 0, 24000],
              [0, 0, 26000, 0],
              [0, 0, 20000, 22000],
              [0, 21000, 24000, 26000],
          ],
          dtype=np.uint16,
      )
      Image.fromarray(band).save(tif_path, compression="tiff_lzw")

      original_max_pixels = Image.MAX_IMAGE_PIXELS
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        downsampled = render._read_and_downsample_landsat_band(
            tif_path, downsample_factor=2
        )
      runtime_warnings = [
          w for w in caught if issubclass(w.category, RuntimeWarning)
      ]
      self.assertEqual(runtime_warnings, [])
      self.assertEqual(Image.MAX_IMAGE_PIXELS, original_max_pixels)
      self.assertTrue(np.isnan(downsampled[0, 0]))
      np.testing.assert_allclose(
          downsampled,
          np.array([[np.nan, 25000.0], [21000.0, 23000.0]]),
          equal_nan=True,
      )

      # Images exceeding 2 * _MAX_LANDSAT_IMAGE_PIXELS still trigger Pillow's
      # DecompressionBombError, and Image.MAX_IMAGE_PIXELS is restored.
      with mock.patch.object(render, "_MAX_LANDSAT_IMAGE_PIXELS", 4):
        with self.assertRaises(Image.DecompressionBombError):
          render._read_and_downsample_landsat_band(
              tif_path, downsample_factor=2
          )
      self.assertEqual(Image.MAX_IMAGE_PIXELS, original_max_pixels)

  def test_landsat_boundary_pixel_coords(self):
    """Verifies Landsat footprint corners project onto AreaDefinition pixels."""
    area_def = AreaDefinition(
        area_id="latlon_grid",
        description="test",
        proj_id="latlon",
        projection={"proj": "latlong"},
        width=20,
        height=10,
        area_extent=(-10.0, -5.0, 10.0, 5.0),
    )
    # 1 deg per pixel: pixel (col=0, row=0) center is at lon=-9.5, lat=4.5.
    lats = np.array([4.5, -4.5, -4.5, 4.5])
    lngs = np.array([-9.5, -9.5, 9.5, 9.5])
    coords = render.landsat_boundary_pixel_coords(area_def, lats, lngs)
    expected = np.array([
        [0.0, 0.0],
        [0.0, 9.0],
        [19.0, 9.0],
        [19.0, 0.0],
    ])
    np.testing.assert_allclose(coords, expected, atol=1e-6)

    with self.assertRaisesRegex(ValueError, "at least 3 vertices"):
      render.landsat_boundary_pixel_coords(area_def, lats[:2], lngs[:2])


if __name__ == "__main__":
  unittest.main()
