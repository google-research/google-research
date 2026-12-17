# Expanded OpenContrails False Color Schemes with Satpy

This package provides open-source [Satpy](https://satpy.readthedocs.io/)
compositors, modifiers, and I/O utilities for generating contrail-identifying
false color RGB schemes from geostationary satellite imagery:

-   **Meteosat Third Generation (MTG) Flexible Combined Imager (FCI)** Level-1c
    data.
-   **GOES-R Advanced Baseline Imager (ABI)** Level-1b data.
-   **Himawari-8/9 Advanced Himawari Imager (AHI)** Level-1b HSD data.

It also provides utilities to load **Expanded OpenContrails** dataset samples
and render corresponding satellite swaths for contrail detection and tracking
models.

> **Supported format:** This package reads only the **Expanded OpenContrails**
> release format (one NetCDF per sample with `satellite`, `scan_start_time`, and
> pyresample `area_definition` attributes plus `contrail_mask`). The original
> [OpenContrails](https://github.com/google-research/google-research/tree/master/opencontrails)
> dataset (GOES-16, Ng et al. 2023,
> [arXiv:2304.02122](https://arxiv.org/abs/2304.02122)) was distributed in a
> different format and is not supported.

--------------------------------------------------------------------------------

## Getting the Data

The **Expanded OpenContrails** label dataset is publicly hosted on Google Cloud
Storage at `gs://expanded_opencontrails_dataset` (anonymous access, no
credentials required). The bucket contains one top-level folder per dataset
subset, each with `train/`, `validation/`, and `test/` subdirectories of
per-sample `.nc` files (along with `{train,validation,test}_index.json` and
`*_stats.json` summaries):

-   `goes16_abi_landsat_colocated/`
-   `goes16_abi_ocean/`
-   `goes18_abi/`
-   `himawari8_ahi/`
-   `himawari8_ahi_landsat_colocated/`
-   `meteosat12_fci/`

You can download individual samples directly from Python using
`fetch_expanded_opencontrails_sample` (via `gcsfs`), or copy folders with
`gcloud storage cp` / `gsutil`.

--------------------------------------------------------------------------------

## Available False Color Schemes

### MTG FCI

1.  **`ash_rgb`**: Contrail Ash RGB (Kulik 2019) adapted directly to raw MTG FCI
    thermal infrared brightness temperatures (`ir_123 - ir_105`,
    `ir_105 - ir_87`, `ir_105`).
2.  **`mtg_ash_rgb`**: Ash RGB applying 3rd-order polynomial Spectral Band
    Adjustment Factors (SBAF; Piontek et al. 2023) to cross-calibrate MTG FCI
    channels (`ir_87`, `ir_105`, `ir_123`) to equivalent GOES-R ABI channels
    (C11, C14, C15).
3.  **`daytime_ash_rgb`**: High-resolution daytime false color composite using
    solar-zenith-corrected visible and near-infrared reflectances with 2D
    Laplacian sharpening (`nir_22`, `nir_13`, `vis_06`).
4.  **`mtg_ash_daytime_blend_rgb`**: Smooth day/night crossfade between
    `daytime_ash_rgb` and `mtg_ash_rgb` across the solar terminator (Solar
    Zenith Angle 88° to 90°).

### GOES-R ABI

1.  **`ash_rgb`**: Contrail Ash RGB (Kulik 2019) applied to GOES-R ABI thermal
    infrared channels (`C15 − C14`, `C14 − C11`, `C14`).
2.  **`daytime_ash_rgb`**: High-resolution daytime composite using
    solar-zenith-corrected visible (C02) and near-infrared (C04, C06)
    reflectances with 2D Laplacian sharpening.
3.  **`ash_daytime_blend_rgb`**: Smooth day/night crossfade between
    `daytime_ash_rgb` and `ash_rgb` across the solar terminator.

### Himawari-8/9 AHI

1.  **`ash_rgb`**: Contrail Ash RGB (Kulik 2019) adapted to Himawari AHI 2 km
    thermal infrared brightness temperatures (`B15 − B14`, `B14 − B11`, `B14`).

### Landsat-8 OLI/TIRS (Collocated Datasets)

For Landsat-collocated Expanded OpenContrails subsets
(`goes16_abi_landsat_colocated` and `himawari8_ahi_landsat_colocated`),
`render_landsat_false_color` renders the contrail false-color composite
(`-(T_B10 − T_B11)`, `1 − R_B9` with CLAHE, `T_B11` with CLAHE) from Level-1
GeoTIFF bands and `MTL.txt` metadata fetched anonymously from
`gs://gcp-public-data-landsat`, and `landsat_boundary_pixel_coords` projects the
Landsat footprint outline onto the geostationary tile.

--------------------------------------------------------------------------------

## Installation

Install directly from GitHub (includes `eumdac` and `gcsfs` for satellite
downloads):

```bash
pip install "git+https://github.com/google-research/google-research.git#subdirectory=contrails/expanded_opencontrails"
```

--------------------------------------------------------------------------------

## Usage & Package Overview

See
[expanded_opencontrails_color_schemes.ipynb](expanded_opencontrails_color_schemes.ipynb)
for an interactive end-to-end walkthrough covering Expanded OpenContrails sample
loading, automatic Level-1 satellite data fetching (anonymous NOAA GCS buckets
for GOES-R ABI and Himawari-8/9 AHI; EUMETSAT Data Store via `eumdac` or local
files for MTG FCI), daytime/nighttime scheme selection, and custom geographic
area rendering.

### Modules

-   [expanded_opencontrails_io.py](expanded_opencontrails_io.py): Downloads and
    loads Expanded OpenContrails release NetCDF samples from
    `gs://expanded_opencontrails_dataset`
    (`fetch_expanded_opencontrails_sample`,
    `read_expanded_opencontrails_sample`, including optional per-labeler masks
    and Landsat-8 collocation metadata), selects day/night-appropriate schemes
    (`solar_zenith_angle_range`, `recommended_color_schemes`), and downloads or
    locates satellite Level-1 files (`fetch_goes_l1b`, `fetch_himawari_hsd`,
    `download_fci_l1c_eumdac`, `find_local_fci_l1c`, `fetch_landsat_l1`,
    `parse_landsat_mtl`).
-   [render.py](render.py): Provides `render_color_schemes` (registering the
    package's Satpy configs and resampling Level-1 geostationary files onto a
    target `AreaDefinition`), `render_landsat_false_color` (Landsat-8 contrail
    false-color RGB), and `landsat_boundary_pixel_coords` (projecting Landsat
    footprint polygons onto geostationary tiles).
-   [compositors.py](compositors.py): Custom Satpy compositors and modifiers
    implementing MTG-to-GOES polynomial SBAF (`MtgToGoesSbafCompositor`),
    mixed-resolution brightness temperature differencing
    (`MixedResolutionDifferenceCompositor`), native-resolution sharpened
    reflectance channels (`ReflectanceToRgbChannelModifier`), and day/night
    crossfading (`BrightenedCrossfadeCompositor`).
-   `etc/composites/{abi,ahi,fci,visir}.yaml` and
    `etc/enhancements/generic.yaml`: Satpy composite recipes and per-channel
    enhancement bounds for each color scheme.

--------------------------------------------------------------------------------

## References

1.  **Kulik (2019)**: Kulik, L. (2019). Master's thesis, Massachusetts Institute
    of Technology, [MIT DSpace](https://dspace.mit.edu/handle/1721.1/124179).
2.  **Piontek et al. (2023)**: Piontek, D. et al., *Multi-Channel Spectral Band
    Adjustment Factors for Thermal Infrared Measurements of Geostationary
    Passive Imagers*, Remote Sensing 15(5), 1247.
    [doi:10.3390/rs15051247](https://www.mdpi.com/2072-4292/15/5/1247).
