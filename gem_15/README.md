# GEM-15: Global Elevation Model (15m) Validation & Benchmarking Suite

> **Preprint:** *[GEM-15: Global surface and terrain elevation models (15 meters) from sub-meter optical stereo imagery](https://eartharxiv.org/repository/view/16034/)* (EarthArXiv, [doi:10.31223/X55N75](https://doi.org/10.31223/X55N75))

This directory contains the validation, benchmarking, and figure generation
code for **GEM-15** (15m resolution):

1. **Satellite, Aerial and Drone LiDAR DSM & DTM Benchmarks**
   (`validate_gem15_against_lidar.py`): Evaluates GEM-15 DSM and DTM against 12
   high-resolution (1m) airborne and drone LiDAR reference datasets across 6
   continents, alongside global 30m satellite DEM baselines (Copernicus GLO-30,
   ALOS AW3D30, NASADEM, and FABDEM), including multi-year temporal evaluation
   across US NEON (2013–2025).
2. **Global GNSS / CORS Geodetic Station Benchmarks**
   (`validate_gem15_against_cors.py`): Evaluates GEM-15 against 4,071
   international CORS geodetic stations (2025) worldwide.
3. **Percentile Benchmarks** (`validate_lidar_percentiles.py`):
   Evaluates GEM-15 $P_{95}$, DSM, $P_{5}$, and DTM layers against 15m
   percentile aggregations of 1m airborne and drone LiDAR.
4. **Figures & Visualizations** (`plots/`, `main_figure_3d_generation.py`,
   `generate_hydrology_figure.py`, `generate_forestry_figure.py`,
   `generate_urban_figure.py`):
   Generates all quantitative benchmark charts, stratified slope/canopy
   analyses, error distribution plots, qualitative multi-dataset comparisons, 3D
   digital twin visualizations, and environmental application figures.

## Dataset Access (v1.1)

* **Earth Engine App**: Explore the elevation layers interactively through the
  [GEM-15 Earth Engine App](https://climate-and-sustainability.projects.earthengine.app/view/gem-15).
* **Earth Engine Catalog**: View metadata and Earth Engine access snippets in
  the [Earth Engine Catalog (`projects/climate-and-sustainability/assets/gem-15_v1_1`)](https://developers.google.com/earth-engine/datasets/catalog/projects_climate-and-sustainability_assets_gem-15_v1_1)
  (legacy v1.0 remains available at
  `projects/climate-and-sustainability/assets/gem-15_v1`).
* **Cloud Storage (GCS) COGs**: Access Cloud-Optimized GeoTIFFs (COGs) via
  [Google Cloud Storage](https://storage.googleapis.com/climate-and-sustainability/gem-15_v1.1.0)
  (`gs://climate-and-sustainability/gem-15_v1.1.0`).
* **STAC Catalog**: Ingest the static STAC catalog from the
  [STAC Catalog root (`catalog.json`)](https://storage.googleapis.com/climate-and-sustainability/gem-15_v1.1.0/stac/catalog.json)
  (legacy v1.0 STAC remains available at
  `https://storage.googleapis.com/climate-and-sustainability/gem-15/stac/catalog.json`).

## What's New in v1.1

### Key Changes

* **Multi-sensor 15m DTM model**: Uses Sentinel-1 C-band and NISAR L-band SAR
  data (backscatter and incidence angles) along with GEDI spaceborne LiDAR, RGB
  imagery, and GEM-15 v1 elevations as inputs to an ML model predicting the
  bare-earth `dtm` layer. This reduces striping artifacts across dense forests
  and residual building footprints.
* **Updated DSM layers**: Recomputes the `dsm` and DSM percentile bands using
  the updated bare-earth DTM to keep surface and terrain elevations consistent.
* **Orbit-geometry destriping**: Destripes both the DSM and DTM along ALOS
  orbital tracks (`destriping.py`) following
  [Elkhrachy (2026)](https://eartharxiv.org/repository/view/16205/)
  ([doi:10.31223/X5DV5N](https://doi.org/10.31223/X5DV5N)).
* **EGM2008 vertical datum**: All elevation layers are referenced to the
  EGM2008 geoid vertical datum ([EPSG:3855](https://epsg.io/3855)).

### Top-Level Benchmark Summary (v1.0 vs. v1.1)

All cells report **Baseline / v1.0 / v1.1** in meters (Baseline = Copernicus
GLO-30 for DSM, FABDEM for DTM; **v1.1** in bold):

| Surface | Benchmark | DRMSE (m) | NMAD (m) | RMSE (m) |
|---|---|---|---|---|
| DSM | Aerial LiDAR (9 datasets, ~100M px, pixel-weighted) | 3.97 / 3.38 / **3.36** | 1.56 / 1.52 / **1.46** | 4.63 / 5.03 / **4.45** |
| DSM | Spaceborne GEDI (Global, all slopes) | 5.10 / 5.05 / **4.93** | 1.60 / 1.78 / **1.56** | 10.12 / 10.06 / **10.02** |
| DSM | International GNSS CORS 2025 (Global, 4,071 stations) | 5.80 / 4.92 / **3.89** | 3.54 / 4.20 / **2.77** | 8.73 / 7.10 / **6.26** |
| DTM | Aerial LiDAR (5 paper DTM datasets, 80.4M px) | 3.56 / 4.82 / **1.59** | 1.54 / 1.68 / **0.67** | 4.17 / 6.22 / **1.91** |
| DTM | Aerial LiDAR (all 9 datasets, 100.1M px) | 3.40 / 4.69 / **1.55** | 1.49 / 1.74 / **0.69** | 4.22 / 6.40 / **2.20** |
| DTM | Spaceborne GEDI (Global, all slopes) | 3.18 / 4.19 / **2.80** | 0.60 / 0.86 / **0.46** | 3.59 / 5.50 / **3.31** |

## Setup

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Authenticate with Google Earth Engine:

```bash
earthengine authenticate
```

### Configuring Earth Engine Assets (`ee_assets_config.py`)

All Earth Engine asset paths used across the validation and plotting scripts are
centralized in `ee_assets_config.py`:

* **Public Earth Engine Datasets**: Global satellite DEMs (`GEM-15` v1.1,
  `Copernicus GLO-30`, `ALOS AW3D30`, `NASADEM`, `FABDEM`, `SRTM`), spaceborne
  `GEDI L2A`, land-cover maps (`ESA WorldCover`, `MODIS MCD12Q1`), and the
  UK Environment Agency (`UK/EA/ENGLAND_1M_TERRAIN/2022`) and US NEON
  (`projects/neon-prod-earthengine/assets/DEM/001`) aerial LiDAR collections
  are already available directly in the public Earth Engine catalog and work out
  of the box. All elevation comparisons in the validation and plotting scripts
  are aligned to the EGM2008 vertical datum (`EPSG:3855`), matching GEM-15
  v1.1, Copernicus GLO-30, and FABDEM natively.
* **Validation Aerial & Drone LiDAR Collections**: To run the full aerial/drone
  LiDAR benchmarking across the remaining regions, you must first ingest the
  validation LiDAR datasets into your own Earth Engine project and update the
  corresponding placeholder paths (`projects/YOUR_PROJECT/assets/lidar/...`) in
  `ee_assets_config.py`. Most of these LiDAR collections are publicly available
  from open data repositories (including Canada HRDEM, Spain PNOA, New Zealand
  LINZ, US USGS 3DEP, Brazil Sustainable Landscapes, Indonesia, Mozambique, and
  3D Trees Drone), with the exception of the proprietary Tech Mahindra Drone
  datasets.
* **Geoid Offset Grids**: Similarly, vertical datum transformations require
  geoid height grids (`EGM96`, `EGM2008`, `OSGM15`, `CGVD2013`, `REDNAP`, and
  `NZVD2016`), which can be obtained from public geodetic data sources (such as
  PROJ / Agisoft geoid grids or national mapping agencies), uploaded as Earth
  Engine image assets, and configured in `ee_assets_config.py`
  (`projects/YOUR_PROJECT/assets/geoid_offsets/...`).

## Quickstart Examples

Two standalone example scripts in [`examples/`](examples/) demonstrate how to
read, inspect, and visualize GEM-15 elevation layers over any WGS84 bounding
box:

* **STAC + Cloud-Optimized GeoTIFF Example** (`examples/stac_example.py`):
  Queries the public STAC catalog (`items.ndjson`), loads and merges the
  requested bounding box with `pystac` + `odc-stac`, saves a 6-band GeoTIFF,
  and plots DSM, DTM, and height (`DSM - DTM`):

  ```bash
  python3 examples/stac_example.py \
    --bbox -122.440 37.748 -122.400 37.778 \
    --out_prefix gem15_stac_sf
  ```

* **Earth Engine Python Example** (`examples/ee_example.py`): Loads the public
  Earth Engine collection
  (`projects/climate-and-sustainability/assets/gem-15_v1_1`), computes regional
  statistics over `--bbox`, downloads a GeoTIFF, and plots DSM, DTM, and height:

  ```bash
  python3 examples/ee_example.py \
    --ee_project=your-cloud-project-id \
    --bbox=-122.440,37.748,-122.400,37.778 \
    --out_prefix=gem15_ee_sf
  ```

## Running the Full End-to-End Validation & Plotting Pipeline

To run all validation benchmarks and generate all quantitative and qualitative
figures in one command, launch `run_full_validation_and_benchmarking.sh` with
your Earth Engine Google Cloud project ID:

```bash
./run_full_validation_and_benchmarking.sh \
  --ee_project=your-cloud-project-id \
  --output_root=./validation_outputs
```

Useful options for `run_full_validation_and_benchmarking.sh`:

* `--ee_project=<project_id>`: Google Cloud project ID for Earth Engine
  (required unless `--only_plots` is set).
* `--ee_service_account=<email>`: Optional service account principal to
  impersonate.
* `--output_root=<dir>`: Directory where all CSV metrics and PNG/JPG plots are
  saved (default: `./validation_outputs`).
* `--only_plots`: Skip Earth Engine validation extraction and regenerate all
  plots from existing CSVs in `--output_root`.
* `--wipe`: Clear existing outputs in `--output_root` before running.
* `--gedi_samples=<N>`: Maximum number of GEDI regions to evaluate (default:
  `100000`).
* `--aerial_samples=<N>`: Maximum number of Aerial/Drone LiDAR regions to
  evaluate per dataset (default: `1000`).

## Running Unit Tests

From the `google_research` repository root:

```bash
python3 -m unittest gem_15/metrics_test.py
```

## Citation

If you use GEM-15 or this evaluation suite in your work, please cite the
[GEM-15 preprint](https://eartharxiv.org/repository/view/16034/):

```
@article{batchu2026gem15,
  title={GEM-15: Global surface and terrain elevation models (15 meters) from sub-meter optical stereo imagery},
  author={Batchu, Vishal Venkat and Neumann, Maxim and Li, Tommy and Allen, Brett and Zhang, Jie and Van Arsdale, Christopher},
  journal={EarthArXiv},
  year={2026},
  doi={10.31223/X55N75},
  url={https://eartharxiv.org/repository/view/16034/}
}
```
