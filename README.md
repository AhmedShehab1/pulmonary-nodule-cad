# Pulmonary Nodule CAD (LUNA16)

3D Chest CT data engineering, candidate inspection, and deep learning pipeline for automated pulmonary nodule detection on the [LUNA16](https://luna16.grand-challenge.org/) benchmark.

## Current Capabilities

- **Environment-aware configuration (`pulmonary_cad.config`)**: Resolves `LUNA_DATA_DIR`, `LUNA_CACHE_DIR`, and `LUNA_RUNS_DIR` automatically for local workstations or Google Colab (`/content/luna16`, `/content/cache`, and `/content/drive/MyDrive/luna16_runs`), with environment variable overrides.
- **Patient-to-voxel coordinate geometry (`pulmonary_cad.data.coordinates`)**: Bidirectional transforms (`xyz2irc` and `irc2xyz`) accounting for CT scan origin, anisotropic voxel spacing, and 3D direction cosine matrices.
- **CT volume loading & Hounsfield Unit normalization (`pulmonary_cad.data.ct`)**: Loads `.mhd`/`.raw` scans across LUNA16 `subset0`–`subset9` via SimpleITK, clips intensities to `[-1000, 1000]` HU, and extracts 3D candidate patches with boundary clamping.
- **Persistent compressed patch caching & PyTorch Dataset (`pulmonary_cad.data.cache`, `pulmonary_cad.data.datasets`)**: Sharded `diskcache.FanoutCache` with gzip binary compression (`GzipDisk`), LUNA16 CSV annotation matching (`getCandidateInfoList`), and `LunaDataset` returning `(1, 32, 48, 48)` float32 candidate tensors.
- **Candidate visualization (`pulmonary_cad.visualization.slices`)**: `findPositiveSamples` and `showCandidate` for inspecting orthogonal full-CT views alongside zoomed axial nodule slices.
- **3D CNN nodule classifier (`pulmonary_cad.models`)**: `Conv3dBlock` and `NoduleClassifier3D` featuring 3D batch-normalized input conditioning, four downsampling stages, dynamic flattened head sizing from `input_shape`, Kaiming normal weight initialization with zero biases, and `(logits, probabilities)` outputs.
- **Segmentation nodule masks (`pulmonary_cad.data.masks`)**: `getAnnotationsByUid` groups `annotations.csv` nodules by `series_uid`, and `getCtMask` builds one boolean 3D mask per CT on demand (a millimetre-accurate ball per annotated nodule via `addSphere` / `buildNoduleMask`, same shape as `Ct.hu_a`), with no masks stored on disk.
- **Training orchestration & per-class metrics (`pulmonary_cad.training`, `pulmonary_cad.utils.logging`)**: Validated `TrainingConfig` and CLI entry point (`pulmonary-cad-train` / `python -m pulmonary_cad.training.classifier`), idempotent package logging, `NoduleClassifierTrainer` with device selection, SGD optimization, lazy `DataLoader` factories, CUDA AMP (`bfloat16`/`float16` + `GradScaler`), per-epoch training/validation loops, and pure CPU `EpochMetrics` / `compute_classification_metrics()` with zero-count class guards.

## Architecture Roadmap

- [x] **Stage 1 — Data Pipeline & Visualization**: LUNA16 metadata indexing, SimpleITK CT ingestion, coordinate transforms, gzip disk caching, PyTorch `Dataset`, and slice inspection tools.
- [ ] **Stage 2 — 3D Nodule Classification**: 3D CNN candidate classifier, AMP-enabled training/validation loops, per-class metric tracking, experiment logging, class-balanced sampling, and 3D data augmentation.
- [ ] **Stage 3 — Segmentation & End-to-End CAD**: on-demand nodule masks from annotations (done), 3D U-Net nodule segmentation, connected-component candidate generation, and FROC evaluation.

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
│       │   ├── datasets.py
│       │   └── masks.py
│       ├── models/
│       │   ├── __init__.py
│       │   └── classifier.py
│       ├── training/
│       │   ├── __init__.py
│       │   ├── classifier.py
│       │   ├── config.py
│       │   └── metrics.py
│       ├── utils/
│       │   ├── __init__.py
│       │   └── logging.py
│       └── visualization/
│           ├── __init__.py
│           └── slices.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_classifier.ipynb
│   └── 03_segmentation_masks.ipynb
├── tests/
│   ├── test_classifier_model.py
│   ├── test_coordinates.py
│   ├── test_masks.py
│   ├── test_metrics.py
│   ├── test_training_config.py
│   └── test_training_loop.py
├── AGENTS.md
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

2. Point the pipeline to your LUNA16 dataset, cache, and run output directories (if stored outside the default local paths):

   ```bash
   export LUNA_DATA_DIR="/path/to/luna16"
   export LUNA_CACHE_DIR="/path/to/cache"
   export LUNA_RUNS_DIR="/path/to/runs"
   ```

3. Run the unit test suite (runs on CPU using synthetic fixtures without requiring LUNA16 scans):

   ```bash
   pytest -v
   ```

4. Inspect or launch classifier training from the CLI:

   ```bash
   pulmonary-cad-train --help
   python -m pulmonary_cad.training.classifier --epochs 1 --batch-size 32
   ```

## Google Colab Setup

1. Open [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) to stage LUNA16 subsets from Google Drive onto Colab's local SSD (`/content/luna16`), index candidates, and inspect orthogonal CT slices.
2. Open [notebooks/02_train_classifier.ipynb](notebooks/02_train_classifier.ipynb) to verify GPU/runtime availability, inspect `NoduleClassifier3D` and `NoduleClassifierTrainer`, and run classifier training epochs.
3. Open [notebooks/03_segmentation_masks.ipynb](notebooks/03_segmentation_masks.ipynb) to build nodule masks for `subset0`, overlay them on CT slices, and check every annotated scan.