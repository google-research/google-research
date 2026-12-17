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

"""Unit tests for expanded_opencontrails_io Expanded OpenContrails sample loader and L1b/L1c helpers."""

from __future__ import annotations

import bz2
import contextlib
import datetime
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock
import warnings

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
  sys.path.insert(0, _CURRENT_DIR)

# pylint: disable=g-import-not-at-top,g-bad-import-order
import numpy as np
from pyresample.area_config import create_area_def
from contrails.expanded_opencontrails import expanded_opencontrails_io
import xarray as xr

# pylint: enable=g-import-not-at-top,g-bad-import-order


def _create_synthetic_sample(
    path,
    *,
    satellite,
    scan_start_time,
    epsg,
    shape = (32, 32),
    extent = (
        500000.0,
        5000000.0,
        532000.0,
        5032000.0,
    ),
    mask_indices = (),
):
  """Creates a small synthetic Expanded OpenContrails NetCDF sample file."""
  mask = np.zeros(shape, dtype=bool)
  for r, c in mask_indices:
    mask[r, c] = True

  area_yaml = (
      f"area_{epsg}:\n"
      f"  description: UTM Zone EPSG {epsg}\n"
      "  projection:\n"
      f"    EPSG: {epsg}\n"
      "  shape:\n"
      f"    height: {shape[0]}\n"
      f"    width: {shape[1]}\n"
      "  area_extent:\n"
      f"    lower_left_xy: [{extent[0]}, {extent[1]}]\n"
      f"    upper_right_xy: [{extent[2]}, {extent[3]}]\n"
  )

  dataset = xr.Dataset(
      {"contrail_mask": (("y", "x"), mask)},
      attrs={
          "satellite": satellite,
          "scan_start_time": scan_start_time,
          "area_definition": area_yaml,
      },
  )
  dataset.to_netcdf(path)


class ExpandedOpenContrailsIoTest(unittest.TestCase):
  """Tests for Expanded OpenContrails sample reading, GOES selection, and FCI matching."""

  # ============================================================================
  # 1. Sample NetCDF Reading Tests
  # ============================================================================

  def test_read_goes_samples(self):
    """Verifies shape, CRS EPSG, timestamp, satellite, and mask on GOES samples."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      sample1_path = os.path.join(tmp_dir, "goes_sample1.nc")
      _create_synthetic_sample(
          sample1_path,
          satellite="GOES-16 ABI",
          scan_start_time="2019-08-23T18:50:21+00:00",
          epsg=32610,
          shape=(32, 32),
          extent=(500000.0, 4000000.0, 532000.0, 4032000.0),
          mask_indices=(),
      )

      sample2_path = os.path.join(tmp_dir, "goes_sample2.nc")
      _create_synthetic_sample(
          sample2_path,
          satellite="GOES-16 ABI",
          scan_start_time="2020-09-23T16:40:16+00:00",
          epsg=32616,
          shape=(32, 32),
          extent=(500000.0, 4000000.0, 532000.0, 4032000.0),
          mask_indices=((0, 0), (1, 1), (2, 2)),
      )

      expected_samples = [
          (
              sample1_path,
              32610,
              datetime.datetime(
                  2019, 8, 23, 18, 50, 21, tzinfo=datetime.timezone.utc
              ),
              0,
          ),
          (
              sample2_path,
              32616,
              datetime.datetime(
                  2020, 9, 23, 16, 40, 16, tzinfo=datetime.timezone.utc
              ),
              3,
          ),
      ]

      for (
          path,
          expected_epsg,
          expected_time,
          expected_mask_sum,
      ) in expected_samples:
        sample = expanded_opencontrails_io.read_expanded_opencontrails_sample(
            path
        )
        self.assertEqual(sample.satellite, "GOES-16 ABI")
        self.assertIsNotNone(sample.scan_start_time.tzinfo)
        self.assertEqual(sample.scan_start_time, expected_time)
        self.assertEqual(sample.area_def.shape, (32, 32))
        self.assertEqual(sample.area_def.crs.to_epsg(), expected_epsg)
        self.assertEqual(sample.contrail_mask.shape, (32, 32))
        self.assertEqual(sample.contrail_mask.dtype, bool)
        self.assertEqual(int(sample.contrail_mask.sum()), expected_mask_sum)

  def test_read_mtg_samples(self):
    """Verifies shape, CRS EPSG, timestamp, satellite, and mask on MTG samples."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      sample1_path = os.path.join(tmp_dir, "mtg_sample1.nc")
      _create_synthetic_sample(
          sample1_path,
          satellite="Meteosat-12 FCI",
          scan_start_time="2025-08-01T06:40:07+00:00",
          epsg=32630,
          shape=(64, 64),
          extent=(500000.0, 5000000.0, 564000.0, 5064000.0),
          mask_indices=(),
      )

      sample2_path = os.path.join(tmp_dir, "mtg_sample2.nc")
      _create_synthetic_sample(
          sample2_path,
          satellite="Meteosat-12 FCI",
          scan_start_time="2025-06-23T08:40:07+00:00",
          epsg=32632,
          shape=(64, 64),
          extent=(500000.0, 5000000.0, 564000.0, 5064000.0),
          mask_indices=((5, 5), (6, 6)),
      )

      expected_samples = [
          (
              sample1_path,
              32630,
              datetime.datetime(
                  2025, 8, 1, 6, 40, 7, tzinfo=datetime.timezone.utc
              ),
              0,
          ),
          (
              sample2_path,
              32632,
              datetime.datetime(
                  2025, 6, 23, 8, 40, 7, tzinfo=datetime.timezone.utc
              ),
              2,
          ),
      ]

      for (
          path,
          expected_epsg,
          expected_time,
          expected_mask_sum,
      ) in expected_samples:
        sample = expanded_opencontrails_io.read_expanded_opencontrails_sample(
            path
        )
        self.assertEqual(sample.satellite, "Meteosat-12 FCI")
        self.assertIsNotNone(sample.scan_start_time.tzinfo)
        self.assertEqual(sample.scan_start_time, expected_time)
        self.assertEqual(sample.area_def.shape, (64, 64))
        self.assertEqual(sample.area_def.crs.to_epsg(), expected_epsg)
        self.assertEqual(sample.contrail_mask.shape, (64, 64))
        self.assertEqual(sample.contrail_mask.dtype, bool)
        self.assertEqual(int(sample.contrail_mask.sum()), expected_mask_sum)

  def test_read_himawari_samples(self):
    """Verifies Himawari sample reading including SH negative-northing UTM."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      cases = [
          (
              os.path.join(tmp_dir, "himawari_generic.nc"),
              "Himawari AHI",
              "2019-10-15T03:00:00+00:00",
              32654,
              (300000.0, 3500000.0, 332000.0, 3532000.0),
              ((1, 2),),
          ),
          (
              os.path.join(tmp_dir, "himawari8_sh.nc"),
              "Himawari-8 AHI",
              "2021-01-10T04:20:00+00:00",
              32755,
              (400000.0, 6200000.0, 432000.0, 6232000.0),
              (),
          ),
          (
              os.path.join(tmp_dir, "himawari9.nc"),
              "Himawari-9 AHI",
              "2023-06-01T02:10:00+00:00",
              32653,
              (400000.0, 3800000.0, 432000.0, 3832000.0),
              ((0, 0), (2, 2)),
          ),
      ]
      for path, sat, scan_iso, epsg, extent, mask_pts in cases:
        _create_synthetic_sample(
            path,
            satellite=sat,
            scan_start_time=scan_iso,
            epsg=epsg,
            shape=(32, 32),
            extent=extent,
            mask_indices=mask_pts,
        )
        sample = expanded_opencontrails_io.read_expanded_opencontrails_sample(
            path
        )
        self.assertEqual(sample.satellite, sat)
        self.assertEqual(sample.area_def.crs.to_epsg(), epsg)
        self.assertEqual(sample.contrail_mask.dtype, bool)
        self.assertEqual(int(sample.contrail_mask.sum()), len(mask_pts))

  def test_read_sample_raises_on_unknown_satellite(self):
    """Verifies ValueError is raised when satellite global attr is unknown."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      bad_path = os.path.join(tmp_dir, "unknown_sat.nc")
      dataset = xr.Dataset(
          {"contrail_mask": (("y", "x"), np.zeros((4, 4), dtype=bool))},
          attrs={
              "satellite": "Meteosat-99 XYZ",
              "scan_start_time": "2025-01-01T00:00:00+00:00",
              "area_definition": (
                  "test_area:\n"
                  "  description: test\n"
                  "  projection:\n"
                  "    EPSG: 32632\n"
                  "  shape:\n"
                  "    height: 4\n"
                  "    width: 4\n"
                  "  area_extent:\n"
                  "    lower_left_xy: [0.0, 0.0]\n"
                  "    upper_right_xy: [4000.0, 4000.0]\n"
              ),
          },
      )
      dataset.to_netcdf(bad_path)

      with self.assertRaisesRegex(ValueError, "Unknown satellite"):
        expanded_opencontrails_io.read_expanded_opencontrails_sample(bad_path)

  def test_read_sample_raises_when_missing_area_definition(self):
    """Verifies ValueError is raised when area_definition attr is missing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      legacy_path = os.path.join(tmp_dir, "missing_area_def.nc")
      dataset = xr.Dataset(
          {"contrail_mask": (("y", "x"), np.zeros((4, 4), dtype=bool))},
          attrs={
              "satellite": "GOES-16 ABI",
              "scan_start_time": "2020-05-28T15:40:00+00:00",
          },
      )
      dataset.to_netcdf(legacy_path)

      with self.assertRaisesRegex(
          ValueError,
          "area_definition.*Expanded OpenContrails.*contrail_mask",
      ):
        expanded_opencontrails_io.read_expanded_opencontrails_sample(
            legacy_path
        )

  def test_read_sample_raises_when_missing_contrail_mask(self):
    """Verifies ValueError is raised when contrail_mask variable is missing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      bad_path = os.path.join(tmp_dir, "missing_contrail_mask.nc")
      dataset = xr.Dataset(
          {"human_pixel_masks": (("y", "x"), np.zeros((4, 4), dtype=np.int8))},
          attrs={
              "satellite": "GOES-16 ABI",
              "scan_start_time": "2020-05-28T15:40:00+00:00",
              "area_definition": (
                  "test_area:\n"
                  "  description: test\n"
                  "  projection:\n"
                  "    EPSG: 32632\n"
                  "  shape:\n"
                  "    height: 4\n"
                  "    width: 4\n"
                  "  area_extent:\n"
                  "    lower_left_xy: [0.0, 0.0]\n"
                  "    upper_right_xy: [4000.0, 4000.0]\n"
              ),
          },
      )
      dataset.to_netcdf(bad_path)

      with self.assertRaisesRegex(
          ValueError,
          "contrail_mask.*Expanded OpenContrails",
      ):
        expanded_opencontrails_io.read_expanded_opencontrails_sample(bad_path)

  # ============================================================================
  # 2. GOES ABI L1b Selection & Fetch Tests (No Network)
  # ============================================================================

  def test_select_goes_l1b_files_exact_channel_order_and_platforms(self):
    """Tests GOES RadF minute-level selection across scans and platforms."""
    scan_time = datetime.datetime(
        2019, 8, 23, 18, 50, 21, tzinfo=datetime.timezone.utc
    )
    prefix = "gcp-public-data-goes-16/ABI-L1b-RadF/2019/235/18"
    listing = [
        # Decoy earlier scan (:40)
        f"{prefix}/OR_ABI-L1b-RadF-M6C02_G16_s20192351840218_e20192351849526_c20192351849573.nc",
        # Target scan (:50) with tenths of a second
        f"{prefix}/OR_ABI-L1b-RadF-M6C15_G16_s20192351850219_e20192351859531_c20192351859580.nc",
        f"{prefix}/OR_ABI-L1b-RadF-M6C02_G16_s20192351850218_e20192351859526_c20192351859573.nc",
        f"{prefix}/OR_ABI-L1b-RadF-M6C04_G16_s20192351850218_e20192351859526_c20192351859560.nc",
        # Wrong platform (G18) decoy
        f"{prefix}/OR_ABI-L1b-RadF-M6C02_G18_s20192351850218_e20192351859526_c20192351859573.nc",
        # Non-matching non-NetCDF decoy
        f"{prefix}/README.txt",
    ]

    selected = expanded_opencontrails_io.select_goes_l1b_files(
        remote_paths=listing,
        scan_start_time=scan_time,
        channels=["C02", "C04", "C15"],
        satellite="GOES-16 ABI",
    )
    self.assertEqual(
        selected,
        [
            f"{prefix}/OR_ABI-L1b-RadF-M6C02_G16_s20192351850218_e20192351859526_c20192351859573.nc",
            f"{prefix}/OR_ABI-L1b-RadF-M6C04_G16_s20192351850218_e20192351859526_c20192351859560.nc",
            f"{prefix}/OR_ABI-L1b-RadF-M6C15_G16_s20192351850219_e20192351859531_c20192351859580.nc",
        ],
    )

    # Verify GOES-18 and GOES-19 platform tags select their respective files
    for sat, tag in (
        ("GOES-17 ABI", "G17"),
        ("GOES-18 ABI", "G18"),
        ("GOES-19 ABI", "G19"),
    ):
      sat_listing = [
          "gcp-public-data-goes-18/ABI-L1b-RadF/2019/235/18/"
          f"OR_ABI-L1b-RadF-M6C02_{tag}_s20192351850218_e20192351859526_c20192351859573.nc"
      ]
      sat_selected = expanded_opencontrails_io.select_goes_l1b_files(
          sat_listing, scan_time, ["C02"], satellite=sat
      )
      self.assertEqual(sat_selected, sat_listing)

  def test_select_goes_l1b_files_raises_when_missing(self):
    """Tests FileNotFoundError when a requested channel is absent."""
    scan_time = datetime.datetime(
        2019, 8, 23, 18, 50, 21, tzinfo=datetime.timezone.utc
    )
    listing = [
        (
            "gcp-public-data-goes-16/ABI-L1b-RadF/2019/235/18/"
            "OR_ABI-L1b-RadF-M6C02_G16_s20192351850218_e20192351859526_c20192351859573.nc"
        ),
    ]
    with self.assertRaisesRegex(FileNotFoundError, "C14"):
      expanded_opencontrails_io.select_goes_l1b_files(
          listing, scan_time, ["C02", "C14"]
      )

  def test_select_goes_l1b_files_raises_when_ambiguous(self):
    """Tests ValueError when multiple files match the same channel and minute."""
    scan_time = datetime.datetime(
        2019, 8, 23, 18, 50, 21, tzinfo=datetime.timezone.utc
    )
    prefix = "gcp-public-data-goes-16/ABI-L1b-RadF/2019/235/18"
    listing = [
        f"{prefix}/OR_ABI-L1b-RadF-M6C02_G16_s20192351850218_e20192351859526_c20192351859573.nc",
        f"{prefix}/OR_ABI-L1b-RadF-M6C02_G16_s20192351850218_e20192351859526_c20192351905000.nc",
    ]
    with self.assertRaisesRegex(ValueError, "Ambiguous"):
      expanded_opencontrails_io.select_goes_l1b_files(
          listing, scan_time, ["C02"]
      )

  def test_fetch_goes_l1b_uses_anon_gcsfs_and_cache(self):
    """Tests fetch_goes_l1b bucket routing, caching, and gcsfs token='anon'."""
    scan_time = datetime.datetime(
        2023, 5, 1, 12, 10, 20, tzinfo=datetime.timezone.utc
    )
    expected_prefix = "gcp-public-data-goes-18/ABI-L1b-RadF/2023/121/12"
    c02_name = "OR_ABI-L1b-RadF-M6C02_G18_s20231211210205_e20231211219510_c20231211219550.nc"
    c14_name = "OR_ABI-L1b-RadF-M6C14_G18_s20231211210205_e20231211219510_c20231211219550.nc"
    downloaded_calls: list[tuple[str, str]] = []
    glob_calls: list[str] = []

    class FakeGCSFileSystem:

      def __init__(self, token):
        if token != "anon":
          raise AssertionError(f"Expected token='anon', got {token!r}")

      def glob(self, pattern):
        glob_calls.append(pattern)
        return [
            f"{expected_prefix}/{c02_name}",
            f"{expected_prefix}/{c14_name}",
        ]

      def get(self, remote_path, local_path):
        downloaded_calls.append((remote_path, local_path))
        with open(local_path, "wb") as handle:
          handle.write(b"fake-netcdf-bytes")

    fake_gcsfs = types.ModuleType("gcsfs")
    fake_gcsfs.GCSFileSystem = FakeGCSFileSystem

    with tempfile.TemporaryDirectory() as tmp_dir:
      # Pre-populate C02 in cache to verify skip-if-present behavior.
      cached_c02 = os.path.join(tmp_dir, c02_name)
      with open(cached_c02, "wb") as handle:
        handle.write(b"cached-c02")

      with mock.patch.dict(sys.modules, {"gcsfs": fake_gcsfs}):
        paths = expanded_opencontrails_io.fetch_goes_l1b(
            scan_start_time=scan_time,
            channels=["C02", "C14"],
            cache_dir=tmp_dir,
            satellite="GOES-18 ABI",
        )

      expected_c14_path = os.path.join(tmp_dir, c14_name)
      self.assertEqual(glob_calls, [f"{expected_prefix}/*.nc"])
      self.assertEqual(paths, [cached_c02, expected_c14_path])
      self.assertEqual(len(downloaded_calls), 1)
      self.assertEqual(downloaded_calls[0][0], f"{expected_prefix}/{c14_name}")
      self.assertEqual(os.path.dirname(downloaded_calls[0][1]), tmp_dir)
      with open(expected_c14_path, "rb") as handle:
        self.assertEqual(handle.read(), b"fake-netcdf-bytes")
      self.assertCountEqual(os.listdir(tmp_dir), [c02_name, c14_name])

  # ============================================================================
  # 3. MTG FCI L1c Filename Matching & Chunk Overlap Tests
  # ============================================================================

  def test_find_local_fci_l1c_matches_repeat_cycle_and_excludes_trail(self):
    """Tests FCI FDHSI + HRFI repeat-cycle matching across subdirectories."""
    # Repeat cycle calculation: 08:40:07 UTC -> rc 0053
    scan_time = datetime.datetime(
        2025, 6, 23, 8, 40, 7, tzinfo=datetime.timezone.utc
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
      fdhsi_dir = os.path.join(tmp_dir, "fdhsi")
      hrfi_dir = os.path.join(tmp_dir, "hrfi")
      os.makedirs(fdhsi_dir)
      os.makedirs(hrfi_dir)

      # Chunk 0035 sensing start is ~8 minutes into the 08:40 repeat cycle
      fdhsi_match = os.path.join(
          fdhsi_dir,
          "W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY---NC4E_C_EUMT_20250623085030_IDPFI_OPE_20250623084810_20250623084848_N__O_0053_0035.nc",
      )
      hrfi_match = os.path.join(
          hrfi_dir,
          "W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-HRFI-FD--CHK-BODY---NC4E_C_EUMT_20250623085030_IDPFI_OPE_20250623084810_20250623084848_N__O_0053_0035.nc",
      )
      # Decoys: CHK-TRAIL (_0041) and adjacent repeat cycle (_0052)
      trail_decoy = os.path.join(
          fdhsi_dir,
          "W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-TRAIL---NC4E_C_EUMT_20250623085055_IDPFI_OPE_20250623084950_20250623085000_N__O_0053_0041.nc",
      )
      prev_cycle_decoy = os.path.join(
          fdhsi_dir,
          "W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY---NC4E_C_EUMT_20250623084030_IDPFI_OPE_20250623083810_20250623083848_N__O_0052_0035.nc",
      )

      for path in (fdhsi_match, hrfi_match, trail_decoy, prev_cycle_decoy):
        with open(path, "wb") as handle:
          handle.write(b"")

      found = expanded_opencontrails_io.find_local_fci_l1c(tmp_dir, scan_time)
      self.assertEqual(found, [fdhsi_match, hrfi_match])

  def test_find_local_fci_l1c_raises_when_fdhsi_or_hrfi_missing(self):
    """Tests actionable FileNotFoundError when HRFI or FDHSI is missing."""
    scan_time = datetime.datetime(
        2025, 8, 1, 6, 40, 7, tzinfo=datetime.timezone.utc
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
      # Only FDHSI present (rc 0041 for 06:40 UTC), HRFI missing
      fdhsi_only = os.path.join(
          tmp_dir,
          "W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY---NC4E_C_EUMT_20250801065030_IDPFI_OPE_20250801064810_20250801064848_N__O_0041_0033.nc",
      )
      with open(fdhsi_only, "wb") as handle:
        handle.write(b"")

      with self.assertRaisesRegex(FileNotFoundError, "HRFI.*EO:EUM:DAT:0665"):
        expanded_opencontrails_io.find_local_fci_l1c(tmp_dir, scan_time)

  def test_estimate_fci_body_chunks_for_mtg_samples(self):
    """Tests FCI chunk estimation on European MTG sample grids."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      sample1_path = os.path.join(tmp_dir, "mtg_sample1.nc")
      _create_synthetic_sample(
          sample1_path,
          satellite="Meteosat-12 FCI",
          scan_start_time="2025-08-01T06:40:07+00:00",
          epsg=32630,
          shape=(64, 64),
          extent=(500000.0, 5500000.0, 564000.0, 5564000.0),
      )

      sample2_path = os.path.join(tmp_dir, "mtg_sample2.nc")
      _create_synthetic_sample(
          sample2_path,
          satellite="Meteosat-12 FCI",
          scan_start_time="2025-06-23T08:40:07+00:00",
          epsg=32632,
          shape=(64, 64),
          extent=(500000.0, 5000000.0, 564000.0, 5064000.0),
      )

      for path in (sample1_path, sample2_path):
        sample = expanded_opencontrails_io.read_expanded_opencontrails_sample(
            path
        )
        min_chunk, max_chunk = (
            expanded_opencontrails_io.estimate_fci_body_chunks(
                sample.area_def, buffer_chunks=1
            )
        )
        self.assertGreaterEqual(min_chunk, 29)
        self.assertLessEqual(max_chunk, 40)
        self.assertLessEqual(min_chunk, max_chunk)

  def test_download_fci_l1c_eumdac_selects_overlapping_chunks_and_caches(self):
    """Tests EUMDAC search, naive sensing_start, chunk selection, and caching."""
    scan_time = datetime.datetime(
        2025, 6, 23, 8, 40, 7, tzinfo=datetime.timezone.utc
    )
    target_area = create_area_def(
        "europe_utm",
        {"proj": "utm", "zone": 32, "datum": "WGS84"},
        width=64,
        height=64,
        area_extent=(500000.0, 5000000.0, 564000.0, 5064000.0),
    )
    min_chunk, _ = expanded_opencontrails_io.estimate_fci_body_chunks(
        target_area, buffer_chunks=1
    )
    sample_chunk = min_chunk

    open_calls: list[tuple[str, str]] = []
    search_calls: list[tuple[str, datetime.datetime, datetime.datetime]] = []

    class FakeProduct:

      def __init__(
          self,
          product_id,
          sensing_start,
          entries,
      ):
        self._id = product_id
        self.sensing_start = sensing_start
        self.entries = tuple(entries)

      def __str__(self):
        return self._id

      def open(self, entry):
        open_calls.append((self._id, entry))
        payload = f"nc-bytes:{self._id}:{os.path.basename(entry)}".encode()
        return contextlib.nullcontext(io.BytesIO(payload))

    class FakeCollection:

      def __init__(self, collection_id):
        self._collection_id = collection_id

      def search(self, dtstart, dtend):
        search_calls.append((self._collection_id, dtstart, dtend))
        if (
            self._collection_id
            == expanded_opencontrails_io.FCI_FDHSI_COLLECTION_ID
        ):
          tag = "FDHSI"
        else:
          tag = "HRFI"
        # Adjacent cycle decoy (08:30) and matching target cycle (08:40) with
        # naive UTC sensing_start as returned by real eumdac.
        decoy = FakeProduct(
            f"{tag}_0830",
            datetime.datetime(2025, 6, 23, 8, 30, 0),
            [f"W_XX-EUMETSAT-{tag}-FD--CHK-BODY---_0052_{sample_chunk:04d}.nc"],
        )
        # Include subdirectory prefix on one entry + CHK-TRAIL + out-of-range
        # chunk decoys.
        target = FakeProduct(
            f"{tag}_0840",
            datetime.datetime(2025, 6, 23, 8, 40, 0),
            [
                f"subdir/W_XX-EUMETSAT-{tag}-FD--CHK-BODY---_0053_{sample_chunk:04d}.nc",
                f"W_XX-EUMETSAT-{tag}-FD--CHK-TRAIL---_0053_0041.nc",
                f"W_XX-EUMETSAT-{tag}-FD--CHK-BODY---_0053_0001.nc",
            ],
        )
        return iter([decoy, target])

    class FakeDataStore:

      def __init__(self, token):
        self._token = token

      def get_collection(self, collection_id):
        return FakeCollection(collection_id)

    class FakeAccessToken:

      def __init__(self, creds):
        self.creds = creds

    fake_eumdac = types.ModuleType("eumdac")
    fake_eumdac.AccessToken = FakeAccessToken
    fake_eumdac.DataStore = FakeDataStore

    with tempfile.TemporaryDirectory() as tmp_dir:
      with mock.patch.dict(sys.modules, {"eumdac": fake_eumdac}):
        with self.assertRaisesRegex(ValueError, "non-empty"):
          expanded_opencontrails_io.download_fci_l1c_eumdac(
              scan_start_time=scan_time,
              area_def=target_area,
              data_dir=tmp_dir,
              consumer_key="",
              consumer_secret="secret",
          )

        paths = expanded_opencontrails_io.download_fci_l1c_eumdac(
            scan_start_time=scan_time,
            area_def=target_area,
            data_dir=tmp_dir,
            consumer_key="key",
            consumer_secret="secret",
        )
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(os.path.dirname(p) == tmp_dir for p in paths))
        self.assertCountEqual(
            os.listdir(tmp_dir),
            [
                f"W_XX-EUMETSAT-FDHSI-FD--CHK-BODY---_0053_{sample_chunk:04d}.nc",
                f"W_XX-EUMETSAT-HRFI-FD--CHK-BODY---_0053_{sample_chunk:04d}.nc",
            ],
        )
        self.assertEqual(len(open_calls), 2)

        # Second call reuses cache without calling product.open again.
        paths_cached = expanded_opencontrails_io.download_fci_l1c_eumdac(
            scan_start_time=scan_time,
            area_def=target_area,
            data_dir=tmp_dir,
            consumer_key="key",
            consumer_secret="secret",
        )
        self.assertEqual(paths_cached, paths)
        self.assertEqual(len(open_calls), 2)

  # ============================================================================
  # 4. Himawari-8/9 AHI HSD Selection & Fetch Tests (No Network)
  # ============================================================================

  def test_resolve_himawari_platform_handover_and_explicit_names(self):
    """Tests Himawari-8 -> Himawari-9 handover at 2022-12-13 05:00 UTC."""
    before_handover = datetime.datetime(
        2022, 12, 13, 4, 50, 0, tzinfo=datetime.timezone.utc
    )
    at_handover = datetime.datetime(
        2022, 12, 13, 5, 0, 0, tzinfo=datetime.timezone.utc
    )
    after_handover = datetime.datetime(
        2023, 1, 1, 0, 0, 0, tzinfo=datetime.timezone.utc
    )

    self.assertEqual(
        expanded_opencontrails_io.resolve_himawari_platform(
            "Himawari AHI", before_handover
        ),
        ("noaa-himawari8", "H08"),
    )
    self.assertEqual(
        expanded_opencontrails_io.resolve_himawari_platform(
            "Himawari AHI", at_handover
        ),
        ("noaa-himawari9", "H09"),
    )
    self.assertEqual(
        expanded_opencontrails_io.resolve_himawari_platform(
            "Himawari AHI", after_handover
        ),
        ("noaa-himawari9", "H09"),
    )
    self.assertEqual(
        expanded_opencontrails_io.resolve_himawari_platform(
            "Himawari-8 AHI", after_handover
        ),
        ("noaa-himawari8", "H08"),
    )
    self.assertEqual(
        expanded_opencontrails_io.resolve_himawari_platform(
            "Himawari-9 AHI", before_handover
        ),
        ("noaa-himawari9", "H09"),
    )
    with self.assertRaisesRegex(ValueError, "Unsupported Himawari satellite"):
      expanded_opencontrails_io.resolve_himawari_platform(
          "GOES-16 ABI", before_handover
      )

  def test_estimate_himawari_segments_north_to_south_and_oob(self):
    """Verifies North->South segment ordering for NH and SH UTM tiles."""
    # Japan (~35N, 139E) -> northern hemisphere -> low segment numbers (2..4)
    nh_area = create_area_def(
        "japan_utm",
        {"proj": "utm", "zone": 54, "datum": "WGS84"},
        width=64,
        height=64,
        area_extent=(300000.0, 3800000.0, 364000.0, 3864000.0),
    )
    # Southern Australia (~35S, 147E, EPSG:32755) -> high segment numbers
    sh_area = create_area_def(
        "australia_utm_sh",
        {"EPSG": 32755},
        width=64,
        height=64,
        area_extent=(400000.0, 6100000.0, 464000.0, 6164000.0),
    )

    nh_min, nh_max = expanded_opencontrails_io.estimate_himawari_segments(
        nh_area, buffer_segments=1
    )
    sh_min, sh_max = expanded_opencontrails_io.estimate_himawari_segments(
        sh_area, buffer_segments=1
    )
    self.assertGreaterEqual(nh_min, 1)
    self.assertLessEqual(nh_max, 5)
    self.assertGreater(sh_min, nh_max)
    self.assertLessEqual(sh_max, 10)

    # Off-disk Europe area (0E, 50N) falls outside the 140.7E Himawari disk
    off_disk_area = create_area_def(
        "europe_oob",
        {"EPSG": 32631},
        width=16,
        height=16,
        area_extent=(400000.0, 5500000.0, 416000.0, 5516000.0),
    )
    with self.assertRaisesRegex(ValueError, "Himawari AHI disk"):
      expanded_opencontrails_io.estimate_himawari_segments(off_disk_area)

  def test_select_himawari_hsd_files_10seg_single_seg_and_dec2019_overlap(self):
    """Tests 10-segment partial selection, S0101 fallback, and Dec 2019 overlap."""
    nh_area = create_area_def(
        "japan_utm",
        {"proj": "utm", "zone": 54, "datum": "WGS84"},
        width=64,
        height=64,
        area_extent=(300000.0, 3800000.0, 364000.0, 3864000.0),
    )
    min_seg, max_seg = expanded_opencontrails_io.estimate_himawari_segments(
        nh_area, buffer_segments=1
    )

    # Case 1: Dec 2019 overlap (both S0101 and S0110..S1010) -> 10-segment only
    scan_dec2019 = datetime.datetime(
        2019, 12, 15, 3, 2, 15, tzinfo=datetime.timezone.utc
    )
    prefix = "noaa-himawari8/AHI-L1b-FLDK/2019/12/15/0300"
    overlap_listing = []
    for band in ("B11", "B14", "B15"):
      overlap_listing.append(
          f"{prefix}/HS_H08_20191215_0300_{band}_FLDK_R20_S0101.DAT.bz2"
      )
      for seg in range(1, 11):
        overlap_listing.append(
            f"{prefix}/HS_H08_20191215_0300_{band}_FLDK_R20_S{seg:02d}10.DAT.bz2"
        )
    # Wrong band / wrong time decoys
    overlap_listing.append(
        f"{prefix}/HS_H08_20191215_0300_B13_FLDK_R20_S0310.DAT.bz2"
    )
    overlap_listing.append(
        f"{prefix}/HS_H08_20191215_0310_B14_FLDK_R20_S0310.DAT.bz2"
    )

    selected_overlap = expanded_opencontrails_io.select_himawari_hsd_files(
        remote_paths=overlap_listing,
        scan_start_time=scan_dec2019,
        channels=expanded_opencontrails_io.HIMAWARI_ASH_CHANNELS,
        satellite="Himawari AHI",
        area_def=nh_area,
    )
    expected_overlap = []
    for band in ("B11", "B14", "B15"):
      for seg in range(min_seg, max_seg + 1):
        expected_overlap.append(
            f"{prefix}/HS_H08_20191215_0300_{band}_FLDK_R20_S{seg:02d}10.DAT.bz2"
        )
    self.assertEqual(selected_overlap, expected_overlap)

    # Case 2: Pre-2019-12-10 single-file S0101 only
    scan_pre2020 = datetime.datetime(
        2019, 8, 1, 2, 0, 0, tzinfo=datetime.timezone.utc
    )
    pre2020_prefix = "noaa-himawari8/AHI-L1b-FLDK/2019/08/01/0200"
    pre2020_listing = [
        f"{pre2020_prefix}/HS_H08_20190801_0200_{band}_FLDK_R20_S0101.DAT.bz2"
        for band in ("B11", "B14", "B15")
    ]
    selected_s0101 = expanded_opencontrails_io.select_himawari_hsd_files(
        remote_paths=pre2020_listing,
        scan_start_time=scan_pre2020,
        channels=expanded_opencontrails_io.HIMAWARI_ASH_CHANNELS,
        satellite="Himawari-8 AHI",
        area_def=nh_area,
    )
    self.assertEqual(selected_s0101, pre2020_listing)

  def test_select_himawari_hsd_files_raises_when_missing_or_ambiguous(self):
    """Verifies FileNotFoundError on missing segment and ValueError on ambiguous."""
    scan_time = datetime.datetime(
        2023, 5, 1, 0, 0, 0, tzinfo=datetime.timezone.utc
    )
    prefix = "noaa-himawari9/AHI-L1b-FLDK/2023/05/01/0000"
    missing_seg_listing = []
    for band in ("B11", "B14", "B15"):
      for seg in range(1, 11):
        if not (band == "B14" and seg == 5):
          missing_seg_listing.append(
              f"{prefix}/HS_H09_20230501_0000_{band}_FLDK_R20_S{seg:02d}10.DAT.bz2"
          )
    with self.assertRaisesRegex(FileNotFoundError, "S0510.*B14"):
      expanded_opencontrails_io.select_himawari_hsd_files(
          remote_paths=missing_seg_listing,
          scan_start_time=scan_time,
          satellite="Himawari AHI",
      )

    ambiguous_listing = [
        f"{prefix}/HS_H09_20230501_0000_B14_FLDK_R20_S0101.DAT.bz2",
        f"{prefix}/HS_H09_20230501_0000_B14_FLDK_R20_S0101.DAT",
    ]
    with self.assertRaisesRegex(ValueError, "Ambiguous"):
      expanded_opencontrails_io.select_himawari_hsd_files(
          remote_paths=ambiguous_listing,
          scan_start_time=scan_time,
          channels=("B14",),
          satellite="Himawari-9 AHI",
      )

  def test_fetch_himawari_hsd_decompresses_bz2_atomically_and_caches(self):
    """Tests anonymous gcsfs fetch, atomic bz2->DAT decompression, and caching."""
    scan_time = datetime.datetime(
        2023, 5, 1, 0, 4, 0, tzinfo=datetime.timezone.utc
    )
    expected_prefix = "noaa-himawari9/AHI-L1b-FLDK/2023/05/01/0000"
    nh_area = create_area_def(
        "japan_utm",
        {"proj": "utm", "zone": 54, "datum": "WGS84"},
        width=64,
        height=64,
        area_extent=(300000.0, 3800000.0, 364000.0, 3864000.0),
    )
    min_seg, max_seg = expanded_opencontrails_io.estimate_himawari_segments(
        nh_area, buffer_segments=1
    )

    remote_files = {}
    for band in ("B11", "B14", "B15"):
      for seg in range(1, 11):
        rpath = (
            f"{expected_prefix}/"
            f"HS_H09_20230501_0000_{band}_FLDK_R20_S{seg:02d}10.DAT.bz2"
        )
        remote_files[rpath] = bz2.compress(
            f"decompressed-{band}-S{seg:02d}10".encode()
        )

    glob_calls: list[str] = []
    open_calls: list[str] = []

    class FakeGCSFileSystem:

      def __init__(self, token):
        if token != "anon":
          raise AssertionError(f"Expected token='anon', got {token!r}")

      def glob(self, pattern):
        glob_calls.append(pattern)
        return sorted(remote_files.keys())

      def open(self, remote_path, mode = "rb"):
        if mode != "rb":
          raise AssertionError(f"Unexpected mode {mode!r}")
        open_calls.append(remote_path)
        return io.BytesIO(remote_files[remote_path])

    fake_gcsfs = types.ModuleType("gcsfs")
    fake_gcsfs.GCSFileSystem = FakeGCSFileSystem

    with tempfile.TemporaryDirectory() as tmp_dir:
      with mock.patch.dict(sys.modules, {"gcsfs": fake_gcsfs}):
        paths = expanded_opencontrails_io.fetch_himawari_hsd(
            scan_start_time=scan_time,
            cache_dir=tmp_dir,
            channels=expanded_opencontrails_io.HIMAWARI_ASH_CHANNELS,
            satellite="Himawari AHI",
            area_def=nh_area,
        )

        expected_count = 3 * (max_seg - min_seg + 1)
        self.assertEqual(glob_calls, [f"{expected_prefix}/*.DAT*"])
        self.assertEqual(len(paths), expected_count)
        self.assertEqual(len(open_calls), expected_count)
        for path in paths:
          self.assertTrue(path.endswith(".DAT"))
          self.assertEqual(os.path.dirname(path), tmp_dir)
          with open(path, "rb") as handle:
            self.assertIn(b"decompressed-", handle.read())
        # Verify no stray .tmp_* files remain in cache_dir
        self.assertFalse(
            any(f.startswith(".tmp_") for f in os.listdir(tmp_dir))
        )

        # Second call reuses decompressed .DAT cache without re-opening GCS
        cached_paths = expanded_opencontrails_io.fetch_himawari_hsd(
            scan_start_time=scan_time,
            cache_dir=tmp_dir,
            channels=expanded_opencontrails_io.HIMAWARI_ASH_CHANNELS,
            satellite="Himawari AHI",
            area_def=nh_area,
        )
        self.assertEqual(cached_paths, paths)
        self.assertEqual(len(open_calls), expected_count)

  # ============================================================================
  # 6. Solar Zenith Angle & Recommended Color Scheme Tests
  # ============================================================================

  def test_solar_zenith_angle_range_day_twilight_night_and_validation(self):
    """Verifies SZA ranges across day/twilight/night without pyorbital warnings."""
    # Equator at prime meridian: noon UTC ~0 deg SZA, sunset ~90 deg,
    # midnight ~180 deg.
    equator_area = create_area_def(
        "equator_prime_meridian",
        {"proj": "latlong", "datum": "WGS84"},
        width=16,
        height=16,
        area_extent=(-2.0, -2.0, 2.0, 2.0),
    )

    with warnings.catch_warnings(record=True) as caught_warnings:
      warnings.simplefilter("always")
      day_min, day_max = expanded_opencontrails_io.solar_zenith_angle_range(
          equator_area,
          datetime.datetime(
              2024, 3, 20, 12, 0, 0, tzinfo=datetime.timezone.utc
          ),
      )
      twilight_min, twilight_max = (
          expanded_opencontrails_io.solar_zenith_angle_range(
              equator_area,
              datetime.datetime(
                  2024, 3, 20, 18, 7, 0, tzinfo=datetime.timezone.utc
              ),
          )
      )
      night_min, night_max = expanded_opencontrails_io.solar_zenith_angle_range(
          equator_area,
          datetime.datetime(2024, 3, 20, 0, 0, 0, tzinfo=datetime.timezone.utc),
      )

    self.assertEqual(caught_warnings, [])
    self.assertLess(day_max, 10.0)
    self.assertLessEqual(day_min, day_max)
    self.assertLess(twilight_min, 90.0)
    self.assertGreater(twilight_max, 90.0)
    self.assertGreater(night_min, 170.0)
    self.assertLessEqual(night_min, night_max)

    with self.assertRaisesRegex(ValueError, "timezone-aware"):
      expanded_opencontrails_io.solar_zenith_angle_range(
          equator_area, datetime.datetime(2024, 3, 20, 12, 0, 0)
      )

  def test_recommended_color_schemes_by_platform_and_lighting(self):
    """Verifies scheme selection for GOES, MTG, and Himawari across day/night."""
    equator_area = create_area_def(
        "equator_prime_meridian",
        {"proj": "latlong", "datum": "WGS84"},
        width=16,
        height=16,
        area_extent=(-2.0, -2.0, 2.0, 2.0),
    )
    day_time = datetime.datetime(
        2024, 3, 20, 12, 0, 0, tzinfo=datetime.timezone.utc
    )
    twilight_time = datetime.datetime(
        2024, 3, 20, 18, 7, 0, tzinfo=datetime.timezone.utc
    )
    night_time = datetime.datetime(
        2024, 3, 20, 0, 0, 0, tzinfo=datetime.timezone.utc
    )

    # GOES-R ABI
    self.assertEqual(
        expanded_opencontrails_io.recommended_color_schemes(
            "GOES-16 ABI", equator_area, day_time
        ),
        ["ash_rgb", "daytime_ash_rgb", "ash_daytime_blend_rgb"],
    )
    self.assertEqual(
        expanded_opencontrails_io.recommended_color_schemes(
            "GOES-18 ABI", equator_area, twilight_time
        ),
        ["ash_rgb", "daytime_ash_rgb", "ash_daytime_blend_rgb"],
    )
    self.assertEqual(
        expanded_opencontrails_io.recommended_color_schemes(
            "GOES-16 ABI", equator_area, night_time
        ),
        ["ash_rgb"],
    )

    # MTG FCI
    self.assertEqual(
        expanded_opencontrails_io.recommended_color_schemes(
            "Meteosat-12 FCI", equator_area, day_time
        ),
        [
            "ash_rgb",
            "mtg_ash_rgb",
            "daytime_ash_rgb",
            "mtg_ash_daytime_blend_rgb",
        ],
    )
    self.assertEqual(
        expanded_opencontrails_io.recommended_color_schemes(
            "Meteosat-12 FCI", equator_area, night_time
        ),
        ["ash_rgb", "mtg_ash_rgb"],
    )

    # Himawari AHI (IR only regardless of lighting)
    self.assertEqual(
        expanded_opencontrails_io.recommended_color_schemes(
            "Himawari-8 AHI", equator_area, day_time
        ),
        ["ash_rgb"],
    )
    self.assertEqual(
        expanded_opencontrails_io.recommended_color_schemes(
            "Himawari AHI", equator_area, night_time
        ),
        ["ash_rgb"],
    )

    with self.assertRaisesRegex(ValueError, "Unknown satellite"):
      expanded_opencontrails_io.recommended_color_schemes(
          "UnknownSat", equator_area, day_time
      )

  # ============================================================================
  # 5. Landsat-Collocated Metadata, GCS Paths, MTL Parsing, & Fetching Tests
  # ============================================================================

  def test_read_landsat_collocated_sample(self):
    """Verifies optional Landsat metadata is loaded when present and None otherwise."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      # Standard non-Landsat sample leaves Landsat fields as None.
      plain_path = os.path.join(tmp_dir, "plain.nc")
      _create_synthetic_sample(
          plain_path,
          satellite="GOES-16 ABI",
          scan_start_time="2020-05-28T15:40:16+00:00",
          epsg=32610,
      )
      plain_sample = (
          expanded_opencontrails_io.read_expanded_opencontrails_sample(
              plain_path
          )
      )
      self.assertIsNone(plain_sample.individual_labeler_masks)
      self.assertIsNone(plain_sample.individual_labeler_instance_masks)
      self.assertIsNone(plain_sample.num_contrails_per_labeler)
      self.assertIsNone(plain_sample.landsat_filename)
      self.assertIsNone(plain_sample.landsat_mask)
      self.assertIsNone(plain_sample.landsat_boundary_lats)
      self.assertIsNone(plain_sample.landsat_boundary_lngs)

      # Landsat-collocated sample populates filename, mask, and 4 corners.
      landsat_path = os.path.join(tmp_dir, "goes16_abi_landsat_colocated.nc")
      landsat_mask = np.zeros((16, 16), dtype=np.int8)
      landsat_mask[2:14, 3:13] = 1
      boundary_lats = np.array([44.3, 42.6, 42.2, 43.9], dtype=np.float32)
      boundary_lngs = np.array(
          [-121.3, -121.9, -119.6, -119.0], dtype=np.float32
      )
      area_yaml = (
          "area_32610:\n"
          "  description: UTM Zone 10N\n"
          "  projection:\n"
          "    EPSG: 32610\n"
          "  shape:\n"
          "    height: 16\n"
          "    width: 16\n"
          "  area_extent:\n"
          "    lower_left_xy: [500000.0, 4467000.0]\n"
          "    upper_right_xy: [1000000.0, 4987000.0]\n"
      )
      dataset = xr.Dataset(
          {
              "contrail_mask": (("y", "x"), np.zeros((16, 16), dtype=bool)),
              "landsat_mask": (("y", "x"), landsat_mask),
              "landsat_boundary_lats": (("boundary_point",), boundary_lats),
              "landsat_boundary_lngs": (("boundary_point",), boundary_lngs),
          },
          attrs={
              "satellite": "GOES-16 ABI",
              "scan_start_time": "2019-08-23T18:50:21+00:00",
              "area_definition": area_yaml,
              "landsat_filename": (
                  "LC08_L1TP_044030_20190823_20190903_01_T1_B10.TIF"
              ),
          },
      )
      dataset.to_netcdf(landsat_path)

      sample = expanded_opencontrails_io.read_expanded_opencontrails_sample(
          landsat_path
      )
      self.assertEqual(
          sample.landsat_filename,
          "LC08_L1TP_044030_20190823_20190903_01_T1_B10.TIF",
      )
      self.assertIsNotNone(sample.landsat_mask)
      self.assertEqual(sample.landsat_mask.dtype, bool)
      self.assertEqual(int(sample.landsat_mask.sum()), 120)
      np.testing.assert_allclose(sample.landsat_boundary_lats, boundary_lats)
      np.testing.assert_allclose(sample.landsat_boundary_lngs, boundary_lngs)

      # Incomplete boundary coordinates (lats without lngs) must raise.
      bad_path = os.path.join(tmp_dir, "bad_landsat.nc")
      dataset.drop_vars("landsat_boundary_lngs").to_netcdf(bad_path)
      with self.assertRaisesRegex(ValueError, "Incomplete Landsat boundary"):
        expanded_opencontrails_io.read_expanded_opencontrails_sample(bad_path)

  def test_parse_landsat_scene_id_and_gcs_paths(self):
    """Verifies USGS Landsat scene ID parsing and public GCS path construction."""
    expected_id = "LC08_L1TP_044030_20190823_20190903_01_T1"
    self.assertEqual(
        expanded_opencontrails_io.parse_landsat_scene_id(
            f"{expected_id}_B10.TIF"
        ),
        expected_id,
    )
    self.assertEqual(
        expanded_opencontrails_io.parse_landsat_scene_id(
            f"/some/dir/{expected_id}_MTL.txt"
        ),
        expected_id,
    )
    self.assertEqual(
        expanded_opencontrails_io.parse_landsat_scene_id(expected_id),
        expected_id,
    )

    mtl_path, band_paths = expanded_opencontrails_io.landsat_gcs_paths(
        f"{expected_id}_B10.TIF", bands=("b9", "B10", "B11")
    )
    prefix = (
        f"gcp-public-data-landsat/LC08/01/044/030/{expected_id}/{expected_id}"
    )
    self.assertEqual(mtl_path, f"{prefix}_MTL.txt")
    self.assertEqual(
        band_paths,
        {
            "B9": f"{prefix}_B9.TIF",
            "B10": f"{prefix}_B10.TIF",
            "B11": f"{prefix}_B11.TIF",
        },
    )

    with self.assertRaisesRegex(ValueError, "Invalid Landsat Level-1 filename"):
      expanded_opencontrails_io.parse_landsat_scene_id("not_a_landsat_file.tif")
    with self.assertRaisesRegex(ValueError, "Invalid Landsat band"):
      expanded_opencontrails_io.landsat_gcs_paths(expected_id, bands=("B12",))
    with self.assertRaisesRegex(ValueError, "non-empty"):
      expanded_opencontrails_io.landsat_gcs_paths(expected_id, bands=())

  def test_parse_landsat_mtl(self):
    """Verifies MTL.txt key-value parsing strips quotes and whitespace."""
    with tempfile.TemporaryDirectory() as tmp_dir:
      mtl_path = os.path.join(tmp_dir, "scene_MTL.txt")
      with open(mtl_path, "w", encoding="utf-8") as mtl_file:
        mtl_file.write(
            "GROUP = L1_METADATA_FILE\n"
            '  DATE_ACQUIRED = "2019-08-23"\n'
            "  RADIANCE_MULT_BAND_10 = 3.3420E-04\n"
            "  K1_CONSTANT_BAND_10 = 774.8853\n"
            "END\n"
        )
      parsed = expanded_opencontrails_io.parse_landsat_mtl(mtl_path)
      self.assertEqual(parsed["DATE_ACQUIRED"], "2019-08-23")
      self.assertEqual(parsed["RADIANCE_MULT_BAND_10"], "3.3420E-04")
      self.assertEqual(parsed["K1_CONSTANT_BAND_10"], "774.8853")

      empty_path = os.path.join(tmp_dir, "empty_MTL.txt")
      with open(empty_path, "w", encoding="utf-8") as empty_file:
        empty_file.write("END\n")
      with self.assertRaisesRegex(ValueError, "No 'KEY = VALUE'"):
        expanded_opencontrails_io.parse_landsat_mtl(empty_path)

  def test_fetch_landsat_l1_caches_and_validates_missing_files(self):
    """Verifies fetch_landsat_l1 downloads once, caches, and errors on 404."""
    scene_id = "LC08_L1TP_137027_20190904_20190917_01_T1"
    prefix = f"gcp-public-data-landsat/LC08/01/137/027/{scene_id}/{scene_id}"
    remote_blobs = {
        f"{prefix}_MTL.txt": b"RADIANCE_MULT_BAND_10 = 3.3420E-04\n",
        f"{prefix}_B10.TIF": b"fake_b10_bytes",
        f"{prefix}_B11.TIF": b"fake_b11_bytes",
    }
    get_calls: list[str] = []

    class _FakeGcsFs:

      def __init__(self, token):
        self.token = token

      def exists(self, path):
        return path in remote_blobs

      def get(self, remote_path, local_path):
        get_calls.append(remote_path)
        with open(local_path, "wb") as out_file:
          out_file.write(remote_blobs[remote_path])

    fake_gcsfs_module = types.SimpleNamespace(GCSFileSystem=_FakeGcsFs)
    with tempfile.TemporaryDirectory() as tmp_dir:
      with mock.patch.dict(sys.modules, {"gcsfs": fake_gcsfs_module}):
        mtl_path, band_paths = expanded_opencontrails_io.fetch_landsat_l1(
            landsat_filename=f"{scene_id}_B10.TIF",
            cache_dir=tmp_dir,
            bands=("B10", "B11"),
        )
        self.assertTrue(os.path.exists(mtl_path))
        self.assertEqual(set(band_paths.keys()), {"B10", "B11"})
        self.assertEqual(len(get_calls), 3)

        # Second call reuses cached files without hitting GCS.
        mtl_path_2, band_paths_2 = expanded_opencontrails_io.fetch_landsat_l1(
            landsat_filename=f"{scene_id}_B10.TIF",
            cache_dir=tmp_dir,
            bands=("B10", "B11"),
        )
        self.assertEqual(mtl_path_2, mtl_path)
        self.assertEqual(band_paths_2, band_paths)
        self.assertEqual(len(get_calls), 3)

        # Requesting a band missing from GCS raises FileNotFoundError.
        with self.assertRaisesRegex(FileNotFoundError, "B9.TIF"):
          expanded_opencontrails_io.fetch_landsat_l1(
              landsat_filename=f"{scene_id}_B10.TIF",
              cache_dir=tmp_dir,
              bands=("B9", "B10", "B11"),
          )

  def test_read_per_labeler_and_instance_masks(self):
    """Verifies optional per-labeler, instance, and contrail-count fields."""
    area_yaml = (
        "area_32610:\n"
        "  description: UTM Zone 10N\n"
        "  projection:\n"
        "    EPSG: 32610\n"
        "  shape:\n"
        "    height: 8\n"
        "    width: 8\n"
        "  area_extent:\n"
        "    lower_left_xy: [500000.0, 4467000.0]\n"
        "    upper_right_xy: [516000.0, 4483000.0]\n"
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
      # Multi-labeler scene with non-zero contrail instances.
      ind_masks = np.zeros((4, 8, 8), dtype=np.int8)
      ind_masks[0, 1:3, 1:3] = 1
      ind_masks[1, 1:3, 2:4] = 1
      inst_masks = np.zeros((4, 2, 8, 8), dtype=np.int8)
      inst_masks[0, 0, 1:3, 1:3] = 1
      inst_masks[1, 0, 1:3, 2:4] = 1
      num_contrails = np.array([1, 1, 0, 0], dtype=np.int32)

      with_instances_path = os.path.join(tmp_dir, "with_instances.nc")
      xr.Dataset(
          {
              "contrail_mask": (("y", "x"), np.zeros((8, 8), dtype=np.int8)),
              "individual_labeler_masks": (
                  ("labeler", "y", "x"),
                  ind_masks,
              ),
              "individual_labeler_instance_masks": (
                  ("labeler", "contrail", "y", "x"),
                  inst_masks,
              ),
              "num_contrails_per_labeler": (("labeler",), num_contrails),
          },
          attrs={
              "satellite": "GOES-18 ABI",
              "scan_start_time": "2023-04-23T20:00:21+00:00",
              "area_definition": area_yaml,
          },
      ).to_netcdf(with_instances_path)

      sample = expanded_opencontrails_io.read_expanded_opencontrails_sample(
          with_instances_path
      )
      self.assertIsNotNone(sample.individual_labeler_masks)
      self.assertEqual(sample.individual_labeler_masks.shape, (4, 8, 8))
      self.assertEqual(sample.individual_labeler_masks.dtype, bool)
      self.assertEqual(int(sample.individual_labeler_masks[0].sum()), 4)
      self.assertIsNotNone(sample.individual_labeler_instance_masks)
      self.assertEqual(
          sample.individual_labeler_instance_masks.shape, (4, 2, 8, 8)
      )
      self.assertEqual(sample.individual_labeler_instance_masks.dtype, bool)
      self.assertIsNotNone(sample.num_contrails_per_labeler)
      np.testing.assert_array_equal(
          sample.num_contrails_per_labeler, num_contrails
      )

      # Zero-contrail scene where the contrail dimension has length 0.
      zero_instances_path = os.path.join(tmp_dir, "zero_instances.nc")
      xr.Dataset(
          {
              "contrail_mask": (("y", "x"), np.zeros((8, 8), dtype=np.int8)),
              "individual_labeler_masks": (
                  ("labeler", "y", "x"),
                  np.zeros((4, 8, 8), dtype=np.int8),
              ),
              "individual_labeler_instance_masks": (
                  ("labeler", "contrail", "y", "x"),
                  np.zeros((4, 0, 8, 8), dtype=np.int8),
              ),
              "num_contrails_per_labeler": (
                  ("labeler",),
                  np.zeros((4,), dtype=np.int32),
              ),
          },
          attrs={
              "satellite": "GOES-18 ABI",
              "scan_start_time": "2023-04-23T20:00:21+00:00",
              "area_definition": area_yaml,
          },
      ).to_netcdf(zero_instances_path)

      zero_sample = (
          expanded_opencontrails_io.read_expanded_opencontrails_sample(
              zero_instances_path
          )
      )
      self.assertIsNotNone(zero_sample.individual_labeler_instance_masks)
      self.assertEqual(
          zero_sample.individual_labeler_instance_masks.shape, (4, 0, 8, 8)
      )

  def test_fetch_expanded_opencontrails_sample(self):
    """Verifies GCS sample fetching, gs:// URIs, caching, and path checks."""
    rel_path = "goes16_abi_ocean/train/132201231738508061.nc"
    remote_key = f"expanded_opencontrails_dataset/{rel_path}"
    alt_key = "custom_bucket/goes18_abi/validation/123.nc"
    remote_blobs = {
        remote_key: b"fake_nc_bytes_1",
        alt_key: b"fake_nc_bytes_2",
    }
    get_calls: list[str] = []

    class _FakeGcsFs:

      def __init__(self, token):
        self.token = token

      def exists(self, path):
        return path in remote_blobs

      def get(self, remote_path, local_path):
        get_calls.append(remote_path)
        with open(local_path, "wb") as out_file:
          out_file.write(remote_blobs[remote_path])

    fake_gcsfs_module = types.SimpleNamespace(GCSFileSystem=_FakeGcsFs)
    with tempfile.TemporaryDirectory() as tmp_dir:
      with mock.patch.dict(sys.modules, {"gcsfs": fake_gcsfs_module}):
        # Relative path downloads once and caches under dataset/split/file.nc.
        local_path = (
            expanded_opencontrails_io.fetch_expanded_opencontrails_sample(
                rel_path, cache_dir=tmp_dir
            )
        )
        self.assertTrue(os.path.exists(local_path))
        self.assertTrue(local_path.endswith(rel_path))
        self.assertEqual(get_calls, [remote_key])

        # Second call reuses the cached file without hitting GCS again.
        cached_path = (
            expanded_opencontrails_io.fetch_expanded_opencontrails_sample(
                f"gs://{remote_key}", cache_dir=tmp_dir
            )
        )
        self.assertEqual(cached_path, local_path)
        self.assertEqual(get_calls, [remote_key])

        # Explicit gs:// URI with a custom bucket downloads properly.
        alt_local = (
            expanded_opencontrails_io.fetch_expanded_opencontrails_sample(
                f"gs://{alt_key}", cache_dir=tmp_dir
            )
        )
        self.assertTrue(os.path.exists(alt_local))
        self.assertEqual(get_calls, [remote_key, alt_key])

        # Missing object raises FileNotFoundError.
        with self.assertRaisesRegex(FileNotFoundError, "not found in GCS"):
          expanded_opencontrails_io.fetch_expanded_opencontrails_sample(
              "goes18_abi/train/missing.nc", cache_dir=tmp_dir
          )

        # Invalid or unsafe paths raise ValueError.
        for bad_path in (
            "",
            "gs://bucket_only",
            "goes18_abi/train/not_netcdf.json",
            "../escape/file.nc",
            "goes18_abi//train/file.nc",
            "goes18_abi\\train\\file.nc",
        ):
          with self.assertRaises(ValueError):
            expanded_opencontrails_io.fetch_expanded_opencontrails_sample(
                bad_path, cache_dir=tmp_dir
            )


if __name__ == "__main__":
  unittest.main()
