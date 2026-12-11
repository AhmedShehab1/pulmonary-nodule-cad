# Pulmonary Nodule CAD (LUNA16)

3D Chest CT data engineering, candidate inspection, and deep learning pipeline for automated pulmonary nodule detection on the [LUNA16](https://luna16.grand-challenge.org/) benchmark.

## Current Capabilities

- **Environment-aware configuration (`pulmonary_cad.config`)**: Resolves `LUNA_DATA_DIR`, `LUNA_CACHE_DIR`, `LUNA_RUNS_DIR`, and the active candidate CSV (`CANDIDATES_CSV_FILENAME`, defaulting to `candidates_V2.csv`, overridable via `LUNA_CANDIDATES_CSV`) automatically for local workstations or Google Colab (`/content/luna16`, `/content/cache`, and `/content/drive/MyDrive/luna16_runs`).
- **Patient-to-voxel coordinate geometry (`pulmonary_cad.data.coordinates`)**: Bidirectional transforms (`xyz2irc` and `irc2xyz`) accounting for CT scan origin, anisotropic voxel spacing, and 3D direction cosine matrices.
- **CT volume loading & Hounsfield Unit normalization (`pulmonary_cad.data.ct`)**: Loads `.mhd`/`.raw` scans across LUNA16 `subset0`–`subset9` via SimpleITK, clips intensities to `[-1000, 1000]` HU, and extracts 3D candidate patches with boundary clamping.
- **Persistent compressed patch caching & PyTorch Dataset (`pulmonary_cad.data.cache`, `pulmonary_cad.data.datasets`)**: Sharded `diskcache.FanoutCache` with gzip binary compression (`GzipDisk`) in candidates-versioned cache scopes (`luna_raw_candidates__candidates_V2`), LUNA16 CSV annotation matching (`getCandidateInfoList`), and `LunaDataset` returning `(1, 32, 48, 48)` float32 candidate tensors.
- **Candidate visualization (`pulmonary_cad.visualization.slices`)**: `findPositiveSamples` and `showCandidate` for inspecting orthogonal full-CT views alongside zoomed axial nodule slices.
- **3D CNN nodule classifier (`pulmonary_cad.models`)**: `Conv3dBlock` and `NoduleClassifier3D` featuring 3D batch-normalized input conditioning, four downsampling stages, dynamic flattened head sizing from `input_shape`, Kaiming normal weight initialization with zero biases, and `(logits, probabilities)` outputs.
- **Training orchestration & per-class metrics (`pulmonary_cad.training`, `pulmonary_cad.utils.logging`)**: Validated `TrainingConfig` and CLI entry point (`pulmonary-cad-train` / `python -m pulmonary_cad.training.classifier`), idempotent package logging, `NoduleClassifierTrainer` with device selection, SGD optimization, lazy `DataLoader` factories, CUDA AMP (`bfloat16`/`float16` + `GradScaler`), per-epoch training/validation loops, and pure CPU `EpochMetrics` / `compute_classification_metrics()` with zero-count class guards.

## Dataset & Candidate Version (`candidates_V2.csv`)

The pipeline uses LUNA16's **`candidates_V2.csv`** by default (`754,975` rows, `1,557` positive candidates / `0.2062%`, across `888` CT scans), paired with `annotations.csv` (`1,186` annotated nodules across `601` scans; diameter `3.2534`–`32.2700 mm`, median `6.4336 mm`).

- **Why V2 over V1 (`candidates.csv`)**: The [LUNA16 data page](https://luna16.grand-challenge.org/Data/) recommends `candidates_V2.csv` because its candidate set detects **`1,166` of `1,186`** annotated nodules (`~98.3%`), whereas the original V1 `candidates.csv` (`551,065` rows, `1,351` positives) detects **`1,120` of `1,186`** (`~94.4%`).
- **Switching versions**: Change `CANDIDATES_CSV_FILENAME` in `src/pulmonary_cad/config.py` (one-line switch) or set `LUNA_CANDIDATES_CSV=candidates.csv` in the environment. Both the in-memory `lru_cache` key and the on-disk `FanoutCache` scope directory (`luna_raw_candidates__candidates_V2` vs `luna_raw_candidates__candidates`) incorporate the candidates filename so stale V1 caches are never served for V2.

## Architecture Roadmap

- [x] **Stage 1 — Data Pipeline & Visualization**: LUNA16 metadata indexing, SimpleITK CT ingestion, coordinate transforms, gzip disk caching, PyTorch `Dataset`, and slice inspection tools.
- [ ] **Stage 2 — 3D Nodule Classification**: 3D CNN candidate classifier, AMP-enabled training/validation loops, per-class metric tracking, experiment logging, class-balanced sampling, and 3D data augmentation.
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
│   └── 02_train_classifier.ipynb
├── tests/
│   ├── test_classifier_model.py
│   ├── test_coordinates.py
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

2. Point the pipeline to your LUNA16 dataset, cache, and run output directories (if stored outside the default local paths; optionally override the candidate CSV filename):

   ```bash
   export LUNA_DATA_DIR="/path/to/luna16"
   export LUNA_CACHE_DIR="/path/to/cache"
   export LUNA_RUNS_DIR="/path/to/runs"
   # Optional: switch back to legacy V1 candidates.csv (defaults to candidates_V2.csv)
   # export LUNA_CANDIDATES_CSV="candidates.csv"
   ```

3. Run the unit test suite (runs on CPU using synthetic fixtures without requiring LUNA16 scans; `tests/test_candidates_v2.py` also verifies real `candidates_V2.csv` and `annotations.csv` counts automatically when `LUNA_DATA_DIR` contains them):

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
