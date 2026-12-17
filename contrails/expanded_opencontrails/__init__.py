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

"""Satpy compositors, modifiers, and utilities for Expanded OpenContrails."""

from __future__ import annotations

import os
import sys
import types

import importlib.resources
from contrails.expanded_opencontrails import compositors
from contrails.expanded_opencontrails import expanded_opencontrails_io
from contrails.expanded_opencontrails import render

# Re-export public API
BrightenedCrossfadeCompositor = compositors.BrightenedCrossfadeCompositor
MixedResolutionDifferenceCompositor = (
    compositors.MixedResolutionDifferenceCompositor
)
MtgToGoesSbafCompositor = compositors.MtgToGoesSbafCompositor
ReflectanceToRgbChannelModifier = compositors.ReflectanceToRgbChannelModifier
render_color_schemes = render.render_color_schemes
render_landsat_false_color = render.render_landsat_false_color
landsat_boundary_pixel_coords = render.landsat_boundary_pixel_coords

DAYTIME_SZA_THRESHOLD_DEG = expanded_opencontrails_io.DAYTIME_SZA_THRESHOLD_DEG
EXPANDED_OPENCONTRAILS_DATASETS = (
    expanded_opencontrails_io.EXPANDED_OPENCONTRAILS_DATASETS
)
EXPANDED_OPENCONTRAILS_PUBLIC_BUCKET = (
    expanded_opencontrails_io.EXPANDED_OPENCONTRAILS_PUBLIC_BUCKET
)
EXPANDED_OPENCONTRAILS_SPLITS = (
    expanded_opencontrails_io.EXPANDED_OPENCONTRAILS_SPLITS
)
GOES_ASH_CHANNELS = expanded_opencontrails_io.GOES_ASH_CHANNELS
GOES_ASH_DAYTIME_CHANNELS = expanded_opencontrails_io.GOES_ASH_DAYTIME_CHANNELS
HIMAWARI_ASH_CHANNELS = expanded_opencontrails_io.HIMAWARI_ASH_CHANNELS
HIMAWARI_PLATFORM_BUCKETS = expanded_opencontrails_io.HIMAWARI_PLATFORM_BUCKETS
LANDSAT_FALSE_COLOR_BANDS = expanded_opencontrails_io.LANDSAT_FALSE_COLOR_BANDS
LANDSAT_PUBLIC_BUCKET = expanded_opencontrails_io.LANDSAT_PUBLIC_BUCKET
ExpandedOpenContrailsSample = (
    expanded_opencontrails_io.ExpandedOpenContrailsSample
)
fetch_expanded_opencontrails_sample = (
    expanded_opencontrails_io.fetch_expanded_opencontrails_sample
)
read_expanded_opencontrails_sample = (
    expanded_opencontrails_io.read_expanded_opencontrails_sample
)
solar_zenith_angle_range = expanded_opencontrails_io.solar_zenith_angle_range
recommended_color_schemes = expanded_opencontrails_io.recommended_color_schemes
fetch_goes_l1b = expanded_opencontrails_io.fetch_goes_l1b
resolve_himawari_platform = expanded_opencontrails_io.resolve_himawari_platform
estimate_himawari_segments = (
    expanded_opencontrails_io.estimate_himawari_segments
)
select_himawari_hsd_files = expanded_opencontrails_io.select_himawari_hsd_files
fetch_himawari_hsd = expanded_opencontrails_io.fetch_himawari_hsd
find_local_fci_l1c = expanded_opencontrails_io.find_local_fci_l1c
estimate_fci_body_chunks = expanded_opencontrails_io.estimate_fci_body_chunks
download_fci_l1c_eumdac = expanded_opencontrails_io.download_fci_l1c_eumdac
parse_landsat_scene_id = expanded_opencontrails_io.parse_landsat_scene_id
landsat_gcs_paths = expanded_opencontrails_io.landsat_gcs_paths
parse_landsat_mtl = expanded_opencontrails_io.parse_landsat_mtl
fetch_landsat_l1 = expanded_opencontrails_io.fetch_landsat_l1

__all__ = [
    "BrightenedCrossfadeCompositor",
    "MixedResolutionDifferenceCompositor",
    "MtgToGoesSbafCompositor",
    "ReflectanceToRgbChannelModifier",
    "render_color_schemes",
    "render_landsat_false_color",
    "landsat_boundary_pixel_coords",
    "DAYTIME_SZA_THRESHOLD_DEG",
    "EXPANDED_OPENCONTRAILS_DATASETS",
    "EXPANDED_OPENCONTRAILS_PUBLIC_BUCKET",
    "EXPANDED_OPENCONTRAILS_SPLITS",
    "GOES_ASH_CHANNELS",
    "GOES_ASH_DAYTIME_CHANNELS",
    "HIMAWARI_ASH_CHANNELS",
    "HIMAWARI_PLATFORM_BUCKETS",
    "LANDSAT_FALSE_COLOR_BANDS",
    "LANDSAT_PUBLIC_BUCKET",
    "ExpandedOpenContrailsSample",
    "fetch_expanded_opencontrails_sample",
    "read_expanded_opencontrails_sample",
    "solar_zenith_angle_range",
    "recommended_color_schemes",
    "fetch_goes_l1b",
    "resolve_himawari_platform",
    "estimate_himawari_segments",
    "select_himawari_hsd_files",
    "fetch_himawari_hsd",
    "find_local_fci_l1c",
    "estimate_fci_body_chunks",
    "download_fci_l1c_eumdac",
    "parse_landsat_scene_id",
    "landsat_gcs_paths",
    "parse_landsat_mtl",
    "fetch_landsat_l1",
    "register",
]


def register():
  """Registers contrail composite and enhancement configs with Satpy.

  Prepends the package's 'etc' directory to satpy.config['config_path'] and
  clears Satpy's composite configuration cache.

  Returns:
      Absolute path to the registered etc directory.
  """
  import satpy  # pylint: disable=g-import-not-at-top
  from satpy.composites.config_loader import load_compositor_configs_for_sensor  # pylint: disable=g-import-not-at-top

  etc_dir = str(importlib.resources.files(__package__) / "etc")

  current_path = list(satpy.config.get("config_path", []))
  if etc_dir not in current_path:
    satpy.config.set(config_path=[etc_dir] + current_path)

  # Clear LRU cache so newly registered YAML configs take effect immediately.
  load_compositor_configs_for_sensor.cache_clear()
  return etc_dir
