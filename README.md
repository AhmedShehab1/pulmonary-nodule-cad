# Pulmonary Nodule CAD (LUNA16)

3D Chest CT data engineering and candidate inspection pipeline for automated pulmonary nodule detection on the [LUNA16](https://luna16.grand-challenge.org/) benchmark.

## Current Capabilities (Data Pipeline)

- **Environment-aware configuration (`pulmonary_cad.config`)**: Resolves `LUNA_DATA_DIR` and `LUNA_CACHE_DIR` automatically for local workstations or Google Colab (`/content/luna16` and `/content/cache` on fast local SSD), with environment variable overrides.
- **Patient-to-voxel coordinate geometry (`pulmonary_cad.data.coordinates`)**: Bidirectional transforms (`xyz2irc` and `irc2xyz`) accounting for CT scan origin, anisotropic voxel spacing, and 3D direction cosine matrices.
- **CT volume loading & Hounsfield Unit normalization (`pulmonary_cad.data.ct`)**: Loads `.mhd`/`.raw` scans across LUNA16 `subset0`–`subset9` via SimpleITK, clips intensities to `[-1000, 1000]` HU, and extracts 3D candidate patches with boundary clamping.
- **Persistent compressed patch caching & PyTorch Dataset (`pulmonary_cad.data.cache`, `pulmonary_cad.data.datasets`)**: Sharded `diskcache.FanoutCache` with gzip binary compression (`GzipDisk`), LUNA16 CSV annotation matching (`getCandidateInfoList`), and `LunaDataset` returning `(1, 32, 48, 48)` float32 candidate tensors.
- **Candidate visualization (`pulmonary_cad.visualization.slices`)**: `findPositiveSamples` and `showCandidate` for inspecting orthogonal full-CT views alongside zoomed axial nodule slices.

## Architecture Roadmap

- [x] **Stage 1 — Data Pipeline & Visualization**: LUNA16 metadata indexing, SimpleITK CT ingestion, coordinate transforms, gzip disk caching, PyTorch `Dataset`, and slice inspection tools.
- [ ] **Stage 2 — 3D Nodule Classification**: 3D CNN candidate classifier, class-balanced sampling, 3D data augmentation, and training/evaluation loops.
- [ ] **Stage 3 — Segmentation & End-to-End CAD**: 3D U-Net nodule segmentation, connected-component candidate generation, and FROC evaluation.

## Repository Structure

```text
pulmonary-nodule-cad/
├── src/
│   └── pulmonary_cad/
│       ├── __init__.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── cache.py
│       │   ├── coordinates.py
│       │   ├── ct.py
│       │   └── datasets.py
│       └── visualization/
│           ├── __init__.py
│           └── slices.py
├── notebooks/
│   └── 01_data_exploration.ipynb
├── tests/
│   └── test_coordinates.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Local Setup & Verification

1. Create and activate a virtual environment, then install the package in editable mode with test dependencies:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   ```

2. Point the pipeline to your LUNA16 dataset and cache directories (if stored outside the default local path):

   ```bash
   export LUNA_DATA_DIR="/path/to/luna16"
   export LUNA_CACHE_DIR="/path/to/cache"
   ```

3. Run the unit test suite:

   ```bash
   pytest -v
   ```

## Google Colab Setup

1. Open [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) in Google Colab.
2. Run Cell 1 to mount Google Drive, clone/pull this repository into `/content/pulmonary-nodule-cad`, install `SimpleITK` and `diskcache`, and install `pulmonary-cad` in editable mode.
3. Run the staging cell to copy `annotations.csv` / `candidates.csv` and unzip the desired `subset*.zip` archives from `/content/drive/MyDrive/luna16` onto Colab's local SSD (`/content/luna16`), with caching directed to `/content/cache`.
4. Run the remaining cells to verify the extracted `.mhd` scan count, index candidates, and render orthogonal CT slices.
