# Pulmonary Nodule CAD (LUNA16)

3D Chest CT data engineering, candidate inspection, and deep learning pipeline for automated pulmonary nodule detection on the [LUNA16](https://luna16.grand-challenge.org/) benchmark.

## Current Capabilities

- **Environment-aware configuration (`pulmonary_cad.config`)**: Resolves `LUNA_DATA_DIR`, `LUNA_CACHE_DIR`, `LUNA_RUNS_DIR`, and the active candidate CSV (`CANDIDATES_CSV_FILENAME`, defaulting to `candidates_V2.csv`, overridable via `LUNA_CANDIDATES_CSV`) automatically for local workstations or Google Colab (`/content/luna16`, `/content/cache`, and `/content/drive/MyDrive/luna16_runs`).
- **Patient-to-voxel coordinate geometry (`pulmonary_cad.data.coordinates`)**: Bidirectional transforms (`xyz2irc` and `irc2xyz`) accounting for CT scan origin, anisotropic voxel spacing, and 3D direction cosine matrices.
- **CT volume loading & Hounsfield Unit normalization (`pulmonary_cad.data.ct`)**: Loads `.mhd`/`.raw` scans across LUNA16 `subset0`–`subset9` via SimpleITK, clips intensities to `[-1000, 1000]` HU, and extracts 3D candidate patches with boundary clamping.
- **Persistent compressed patch caching & patient-level Dataset (`pulmonary_cad.data.cache`, `pulmonary_cad.data.datasets`, `pulmonary_cad.data.prepcache`)**: Sharded `diskcache.FanoutCache` with gzip binary compression (`GzipDisk`) in candidates-versioned cache scopes (`luna_raw_candidates__candidates_V2`), LUNA16 CSV annotation matching (`getCandidateInfoList`), patient-level series validation splitting (`_split_by_series` so all candidates from a CT scan stay in the same split), and `LunaDataset` returning `(1, 32, 48, 48)` float32 candidate tensors.
- **Class-balanced sampling & training-only 3D augmentation (`pulmonary_cad.data.datasets`, `pulmonary_cad.data.augmentation`)**: Configurable negative-to-positive training interleaving (`--balance-ratio`, `--epoch-size`) with per-epoch pool reshuffling, and 3D training-only affine + intensity augmentation (`--augmented` preset with per-transform overrides `--augment-flip`, `--augment-offset`, `--augment-scale`, `--augment-rotate`, `--augment-noise`).
- **Candidate visualization (`pulmonary_cad.visualization.slices`)**: `findPositiveSamples` and `showCandidate` for inspecting orthogonal full-CT views alongside zoomed axial nodule slices.
- **3D CNN nodule classifier (`pulmonary_cad.models`)**: `Conv3dBlock` and `NoduleClassifier3D` featuring 3D batch-normalized input conditioning, four downsampling stages, dynamic flattened head sizing from `input_shape`, Kaiming normal weight initialization with zero biases, and `(logits, probabilities)` outputs.
- **Segmentation nodule masks (`pulmonary_cad.data.masks`)**: `getAnnotationsByUid` groups `annotations.csv` nodules by `series_uid`, and `getCtMask` builds one boolean 3D mask per CT on demand (a millimetre-accurate ball per annotated nodule via `addSphere` / `buildNoduleMask`, same shape as `Ct.hu_a`), with no masks stored on disk.
- **Segmentation slice dataset (`pulmonary_cad.data.seg_datasets`)**: `LunaSegmentationDataset` returns `(7, 96, 96)` HU crops (3 slices above and below, edge slices repeated) with the `(1, 96, 96)` nodule mask of the middle slice; 1 in 3 samples is centred on an annotated nodule at a random offset, the rest are random windows; scans are split with the classifier's patient-level `val_stride` rule; windows are cached with `GzipDisk`.
- **2D segmentation U-Net (`pulmonary_cad.models.unet`)**: `NoduleUNet2D` maps the `(7, H, W)` HU stack to a `(1, H, W)` nodule map of the middle slice; `BatchNorm2d` input layer (like the classifier's `tail_batchnorm`), 4 pooling levels with padded convolutions so the output keeps the input size (H and W divisible by 16), transposed-conv upsampling with skip connections, and `(logits, probabilities)` outputs.
- **Training orchestration, metrics & TensorBoard diagnostics (`pulmonary_cad.training`, `pulmonary_cad.utils.logging`)**: Validated `TrainingConfig` and CLI entry point (`pulmonary-cad-train` / `python -m pulmonary_cad.training.classifier`), idempotent package logging, `NoduleClassifierTrainer` with device selection, SGD optimization, lazy `DataLoader` factories, hardware-only `bfloat16` CUDA AMP (falling back to `float16` + `GradScaler` when native `bfloat16` is unavailable), atomic checkpointing (`last.pt` and `best.pt` via `--checkpoint-metric {f1,recall,auc,loss}`), pure CPU `EpochMetrics` (`pr/precision`, `pr/recall`, `pr/f1`, `roc/auc` plus per-class loss/accuracy with zero-count guards), and TensorBoard PR curves (`pr/curve`) and split positive-probability histograms (`prob/pos`, `prob/neg`).

## Dataset & Candidate Version (`candidates_V2.csv`)

The pipeline uses LUNA16's **`candidates_V2.csv`** by default (`754,975` rows, `1,557` positive candidates / `0.2062%`, across `888` CT scans), paired with `annotations.csv` (`1,186` annotated nodules across `601` scans; diameter `3.2534`–`32.2700 mm`, median `6.4336 mm`).

- **Why V2 over V1 (`candidates.csv`)**: The [LUNA16 data page](https://luna16.grand-challenge.org/Data/) recommends `candidates_V2.csv` because its candidate set detects **`1,166` of `1,186`** annotated nodules (`~98.3%`), whereas the original V1 `candidates.csv` (`551,065` rows, `1,351` positives) detects **`1,120` of `1,186`** (`~94.4%`).
- **Switching versions**: Change `CANDIDATES_CSV_FILENAME` in `src/pulmonary_cad/config.py` (one-line switch) or set `LUNA_CANDIDATES_CSV=candidates.csv` in the environment. Both the in-memory `lru_cache` key and the on-disk `FanoutCache` scope directory (`luna_raw_candidates__candidates_V2` vs `luna_raw_candidates__candidates`) incorporate the candidates filename so stale V1 caches are never served for V2.

## Architecture Roadmap

- [x] **Stage 1 — Data Pipeline & Visualization**: LUNA16 metadata indexing, SimpleITK CT ingestion, coordinate transforms, gzip disk caching, PyTorch `Dataset`, and slice inspection tools.
- [ ] **Stage 2 — 3D Nodule Classification**: 3D CNN candidate classifier, AMP-enabled training/validation loops, per-class metric tracking, experiment logging, class-balanced sampling, and 3D data augmentation.
- [ ] **Stage 3 — Segmentation & End-to-End CAD**: on-demand nodule masks from annotations (done), 7-slice segmentation dataset (done), 3D U-Net nodule segmentation, connected-component candidate generation, and FROC evaluation.

## Repository Structure

```text
pulmonary-nodule-cad/
├── src/
│   └── pulmonary_cad/
│       ├── __init__.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── augmentation.py
│       │   ├── cache.py
│       │   ├── coordinates.py
│       │   ├── ct.py
│       │   ├── datasets.py
│       │   ├── masks.py
│       │   ├── prepcache.py
│       │   └── seg_datasets.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── classifier.py
│       │   └── unet.py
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
│   ├── 03_segmentation_masks.ipynb
│   └── 04_train_segmentation.ipynb
├── tests/
│   ├── test_augmentation.py
│   ├── test_balanced_sampling.py
│   ├── test_candidates_v2.py
│   ├── test_checkpoints_and_tb.py
│   ├── test_classifier_model.py
│   ├── test_coordinates.py
│   ├── test_masks.py
│   ├── test_metrics.py
│   ├── test_seg_datasets.py
│   ├── test_training_config.py
│   ├── test_training_loop.py
│   └── test_unet.py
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

## Classifier Experiments

Compare unbalanced baselines, 1:1 class-balanced sampling, and 3D training-only augmentation directly from the CLI (all runs log scalars, `pr/curve`, `prob/pos`, and `prob/neg` to TensorBoard under `$LUNA_RUNS_DIR`):

```bash
# Unbalanced baseline
python -m pulmonary_cad.training.classifier \
  --balance-ratio 0 --epochs 3 --batch-size 64 --num-workers 6 \
  --comment unbalanced_baseline

# 1:1 balanced sampling
python -m pulmonary_cad.training.classifier \
  --balance-ratio 1 --epoch-size 50000 --epochs 10 --batch-size 64 --num-workers 6 \
  --checkpoint-metric f1 --comment balanced_only

# 1:1 balanced sampling + standard 3D augmentation preset
python -m pulmonary_cad.training.classifier \
  --balance-ratio 1 --augmented --epoch-size 50000 --epochs 15 --batch-size 64 --num-workers 6 \
  --checkpoint-metric f1 --comment balanced_aug
```

Override individual transforms on top of `--augmented` (or enable a single transform without `--augmented`) using `--augment-flip`, `--augment-offset`, `--augment-scale`, `--augment-rotate`, and `--augment-noise` (for example, `--augmented --augment-noise 0.0`).

## Google Colab Setup

1. Open [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) to stage LUNA16 subsets from Google Drive onto Colab's local SSD (`/content/luna16`), index candidates, and inspect orthogonal CT slices.
2. Open [notebooks/02_train_classifier.ipynb](notebooks/02_train_classifier.ipynb) to stage configurable subsets, warm the local SSD cache, run balanced + augmented smoke tests or CLI ablation presets, verify checkpoint reload parity, and inspect TensorBoard scalars, PR curves, and probability histograms.
3. Open [notebooks/03_segmentation_masks.ipynb](notebooks/03_segmentation_masks.ipynb) to build nodule masks for `subset0`, overlay them on CT slices, and check every annotated scan.
4. Open [notebooks/04_train_segmentation.ipynb](notebooks/04_train_segmentation.ipynb) to build the train/validation segmentation datasets for `subset0` and look at nodule and random samples; the U-Net and its training are added here in later steps.