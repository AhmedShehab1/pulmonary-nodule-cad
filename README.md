# Pulmonary Nodule CAD (LUNA16)

A system that takes a raw chest CT scan and returns a short list of likely lung nodules. A 2D U-Net sweeps the whole scan and marks suspicious spots, then a small 3D network looks closely at each spot and decides. Built and tested on the public [LUNA16](https://luna16.grand-challenge.org/) dataset.

[![Opening scene of the story deck: a real chest CT with one 6.4 mm nodule marked](docs/images/story-title.webp)](story/README.md)

**See the whole project as a story**: `npm install && npm run build:story && open story/dist/index.html`. It follows one real nodule through one real scan, from the raw file to the final test ([how it works](story/README.md)).

<!-- results -->

Research prototype, not a diagnostic tool.

## Current Capabilities

- **Environment-aware configuration (`pulmonary_cad.config`)**: Resolves `LUNA_DATA_DIR`, `LUNA_CACHE_DIR`, `LUNA_RUNS_DIR`, and the active candidate CSV (`CANDIDATES_CSV_FILENAME`, defaulting to `candidates_V2.csv`, overridable via `LUNA_CANDIDATES_CSV`) automatically for local workstations or Google Colab (`/content/luna16`, `/content/cache`, and `/content/drive/MyDrive/luna16_runs`).
- **Patient-to-voxel coordinate geometry (`pulmonary_cad.data.coordinates`)**: Bidirectional transforms (`xyz2irc` and `irc2xyz`) accounting for CT scan origin, anisotropic voxel spacing, and 3D direction cosine matrices.
- **CT volume loading & Hounsfield Unit normalization (`pulmonary_cad.data.ct`)**: Loads `.mhd`/`.raw` scans across LUNA16 `subset0`–`subset9` via SimpleITK, clips intensities to `[-1000, 1000]` HU, and extracts 3D candidate patches with boundary clamping.
- **Persistent compressed patch caching & patient-level Dataset (`pulmonary_cad.data.cache`, `pulmonary_cad.data.datasets`, `pulmonary_cad.data.prepcache`)**: Sharded `diskcache.FanoutCache` storing exact `int16` HU crops as gzip-compressed binary payloads (`GzipDisk`) in format- and candidates-versioned cache scopes (`luna_raw_candidates_i16__candidates_V2`), LUNA16 CSV annotation matching (`getCandidateInfoList`), a hard `subset9` held-out test guard (`HeldOutLeakError`), patient-level series validation splitting (`_split_by_series`), and `LunaDataset` returning `(1, 32, 48, 48)` float32 candidate tensors.
- **Class-balanced sampling & training-only 3D augmentation (`pulmonary_cad.data.datasets`, `pulmonary_cad.data.augmentation`)**: Configurable negative-to-positive training interleaving (`--balance-ratio`, `--epoch-size`) with per-epoch pool reshuffling, and 3D training-only affine + intensity augmentation (`--augmented` preset with per-transform overrides `--augment-flip`, `--augment-offset`, `--augment-scale`, `--augment-rotate`, `--augment-noise`).
- **Candidate visualization (`pulmonary_cad.visualization.slices`)**: `findPositiveSamples` and `showCandidate` for inspecting orthogonal full-CT views alongside zoomed axial nodule slices.
- **3D CNN nodule classifier (`pulmonary_cad.models`)**: `Conv3dBlock` and `NoduleClassifier3D` featuring 3D batch-normalized input conditioning, four downsampling stages, dynamic flattened head sizing from `input_shape`, Kaiming normal weight initialization with zero biases, and `(logits, probabilities)` outputs.
- **Segmentation nodule masks (`pulmonary_cad.data.masks`)**: `getAnnotationsByUid` groups `annotations.csv` nodules by `series_uid`, and `getCtMask` builds one boolean 3D mask per CT on demand (a millimetre-accurate ball per annotated nodule via `addSphere` / `buildNoduleMask`, same shape as `Ct.hu_a`), with no masks stored on disk.
- **Segmentation slice dataset (`pulmonary_cad.data.seg_datasets`)**: `LunaSegmentationDataset` returns `(7, 96, 96)` HU crops (3 slices above and below, edge slices repeated) with the `(1, 96, 96)` nodule mask of the middle slice; 1 in 3 samples is centred on an annotated nodule at a random offset, the rest are random windows; scans are split with the classifier's patient-level `val_stride` rule; windows are cached with `GzipDisk`.
- **2D segmentation U-Net (`pulmonary_cad.models.unet`)**: `NoduleUNet2D` maps the `(7, H, W)` HU stack to a `(1, H, W)` nodule map of the middle slice; `BatchNorm2d` input layer (like the classifier's `tail_batchnorm`), 4 pooling levels with padded convolutions so the output keeps the input size (H and W divisible by 16), transposed-conv upsampling with skip connections, and `(logits, probabilities)` outputs.
- **Segmentation training (`pulmonary_cad.training.seg_losses`, `seg_metrics`, `seg_config`, `segmentation`)**: soft Dice loss `diceLoss` (summed over the batch by default, `per_sample=True` for one Dice per sample, computed in float32), pixel Dice / recall / precision plus per-sample nodule hit rate and false-alarm rate on empty windows (`countSegBatch`, `compute_segmentation_metrics`), a validated `SegTrainingConfig`, and `SegmentationTrainer` (Adam, CUDA AMP, `shuffle=False` so the 1-nodule-then-2-random order of each epoch is kept, `last.pt` / `best.pt` by `checkpoint_metric` in `{dice, recall, hit_rate, loss}`, TensorBoard and `run_summary.json` under `<runs>/segmentation/<timestamp>_<comment>/`). The segmentation dataset also refuses held-out `subset9` scans (`HeldOutLeakError`).
- **Whole-scan segmentation candidates (`pulmonary_cad.inference.seg_candidates`)**: `predictScanProbs` runs the U-Net on every slice of a full scan (7-slice windows, full `512 x 512`) and stacks the maps into a 3D probability volume; `groupCandidates` thresholds it (`prob >= 0.5` by default) and groups touching voxels into 3D blobs (`scipy.ndimage.label`, probability-weighted centre of mass); `blobsToCandidates` converts blob centres to mm with `irc2xyz`; `findScanCandidates` does all three for one scan at several thresholds; `writeCandidatesCsv` / `readCandidatesCsv` store the hand-off file (`seriesuid,coordX,coordY,coordZ,seg_prob,voxels`).
- **Detection scoring (`pulmonary_cad.inference.seg_evaluation`, `froc`)**: LUNA16 hit rule (a candidate within a nodule's radius finds it; a candidate near no nodule is a false candidate), `DetectionCounts` summed over scans with per-nodule recall and false candidates per scan, and `computeFroc` for the official FROC sensitivities at `1/8`–`8` false positives per scan and their average (CPM).
- **Classifier on segmentation candidates (`pulmonary_cad.inference.classify_candidates`)**: `loadClassifier` rebuilds `NoduleClassifier3D` from a training `best.pt`, `scoreCandidates` cuts a `(32, 48, 48)` cube around each U-Net candidate and returns the classifier's nodule probability, `scoreCandidatesAllViews` scores each cube with several classifiers and on mirrored copies (ensemble and test-time flips), and `keepNodules` keeps the candidates at or above the classifier's validation-chosen threshold.
- **Training orchestration, metrics & TensorBoard diagnostics (`pulmonary_cad.training`, `pulmonary_cad.utils.logging`)**: Validated `TrainingConfig` and CLI entry point (`pulmonary-cad-train` / `python -m pulmonary_cad.training.classifier`), idempotent package logging, `NoduleClassifierTrainer` with device selection, SGD optimization, lazy `DataLoader` factories, hardware-only `bfloat16` CUDA AMP (falling back to `float16` + `GradScaler` when native `bfloat16` is unavailable), atomic checkpointing (`last.pt` and `best.pt` via `--checkpoint-metric {f1,recall,auc,loss}`), pure CPU `EpochMetrics` (`pr/precision`, `pr/recall`, `pr/f1`, `roc/auc` plus per-class loss/accuracy with zero-count guards), and TensorBoard PR curves (`pr/curve`) and split positive-probability histograms (`prob/pos`, `prob/neg`).

## Dataset & Candidate Version (`candidates_V2.csv`)

The pipeline uses LUNA16's **`candidates_V2.csv`** by default (`754,975` rows, `1,557` positive candidates / `0.2062%`, across `888` CT scans), paired with `annotations.csv` (`1,186` annotated nodules across `601` scans; diameter `3.2534`–`32.2700 mm`, median `6.4336 mm`).

- **Why V2 over V1 (`candidates.csv`)**: The [LUNA16 data page](https://luna16.grand-challenge.org/Data/) recommends `candidates_V2.csv` because its candidate set detects **`1,166` of `1,186`** annotated nodules (`~98.3%`), whereas the original V1 `candidates.csv` (`551,065` rows, `1,351` positives) detects **`1,120` of `1,186`** (`~94.4%`).
- **Switching versions**: Change `CANDIDATES_CSV_FILENAME` in `src/pulmonary_cad/config.py` (one-line switch) or set `LUNA_CANDIDATES_CSV=candidates.csv` in the environment. Both the in-memory `lru_cache` key and the on-disk `FanoutCache` scope directory (`luna_raw_candidates_i16__candidates_V2` vs `luna_raw_candidates_i16__candidates`) incorporate the format and candidates filename so legacy float32 or V1 caches are never served for V2.

## Architecture Roadmap

- [x] **Stage 1 — Data Pipeline & Visualization**: LUNA16 metadata indexing, SimpleITK CT ingestion, coordinate transforms, gzip disk caching, PyTorch `Dataset`, and slice inspection tools.
- [ ] **Stage 2 — 3D Nodule Classification**: 3D CNN candidate classifier, AMP-enabled training/validation loops, per-class metric tracking, experiment logging, class-balanced sampling, and 3D data augmentation.
- [ ] **Stage 3 — Segmentation & End-to-End CAD**: on-demand nodule masks from annotations (done), 7-slice segmentation dataset (done), 2D U-Net nodule segmentation with Dice-loss training (done), connected-component candidate generation (done), U-Net + classifier pipeline with FROC/CPM evaluation on validation scans (done), and the one-time `subset9` test of the joined system.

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
│       ├── inference/
│       │   ├── __init__.py
│       │   ├── classify_candidates.py
│       │   ├── froc.py
│       │   ├── seg_candidates.py
│       │   └── seg_evaluation.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── classifier.py
│       │   └── unet.py
│       ├── training/
│       │   ├── __init__.py
│       │   ├── classifier.py
│       │   ├── config.py
│       │   ├── evaluation.py
│       │   ├── metrics.py
│       │   ├── run_summary.py
│       │   ├── seg_config.py
│       │   ├── seg_losses.py
│       │   ├── seg_metrics.py
│       │   └── segmentation.py
│       ├── utils/
│       │   ├── __init__.py
│       │   ├── logging.py
│       │   └── provenance.py
│       └── visualization/
│           ├── __init__.py
│           └── slices.py
├── scripts/
│   ├── benchmark_cache.py
│   ├── collect_run_summaries.py
│   ├── estimate_cache_budget.py
│   ├── evaluate_classifier.py
│   ├── evaluate_joined_system.py
│   ├── export_story_*.py
│   ├── train_segmentation.py
│   └── build_single_file.mjs
├── story/                      # the presentation (see story/README.md)
├── presentation/               # story rules, recorded results, shared engine
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_classifier.ipynb
│   ├── 03_segmentation_masks.ipynb
│   ├── 04_train_segmentation.ipynb
│   ├── 04_train_subsets_0_5.ipynb
│   ├── 05_segmentation_candidates.ipynb
│   └── 06_segmentation_classifier.ipynb
├── tests/
│   ├── test_augmentation.py
│   ├── test_balanced_sampling.py
│   ├── test_budget_and_collect.py
│   ├── test_candidates_v2.py
│   ├── test_classify_candidates.py
│   ├── test_checkpoints_and_tb.py
│   ├── test_classifier_model.py
│   ├── test_coordinates.py
│   ├── test_evaluation.py
│   ├── test_export_story_assets.py
│   ├── test_froc.py
│   ├── test_heldout_guard.py
│   ├── test_int16_cache.py
│   ├── test_metrics.py
│   ├── test_run_summary.py
│   ├── test_masks.py
│   ├── test_metrics.py
│   ├── test_dice_loss.py
│   ├── test_seg_candidates.py
│   ├── test_seg_datasets.py
│   ├── test_seg_evaluation.py
│   ├── test_seg_metrics.py
│   ├── test_seg_training.py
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

### Act II: Subsets 0–5 Training & Held-Out `subset9` Evaluation

The pre-registered Act II training protocol (documented in [presentation/STORY.md](presentation/STORY.md)) scales training to LUNA16 `subset0`–`subset5` while strictly holding out `subset9` (which contains the Act I protagonist scan) as a one-time final test set:

- **Held-out guard**: `LunaDataset` rejects any `subset9` series in training, validation, or cache-warming datasets (`HeldOutLeakError`). `subset9` may only be loaded via `LunaDataset(heldout_test=True)` during `--final-test`.
- **Compressed `int16` cache scope**: Candidate crops are stored losslessly as gzip-compressed `int16` HU bytes in `luna_raw_candidates_i16__candidates_V2` and decoded back to `float32` on load, keeping legacy float32 caches isolated.
- **Pre-staging disk budget**: Check V2 candidate counts and `/content` disk headroom before unzipping with `python scripts/estimate_cache_budget.py --subsets 0 1 2 3 4 5 --free-path /content`.
- **Reproducible runs & summaries**: Pass `--seed <N>` to `pulmonary_cad.training.classifier`; each run writes `run_summary.json` next to `checkpoints/`.
- **Validation & one-time final test**: Run `python scripts/evaluate_classifier.py --checkpoint <run>/checkpoints/best.pt --split val` to compute per-nodule recall (with V2 ceiling), FROC points (`0.5/1/2/4/8` FP/scan), and the validation-chosen `<= 4` FP/scan threshold. Evaluate the single winning checkpoint once on `subset9` with `--split test --final-test --threshold-from <run>/eval_val.json`.
- **Collect deck JSONs**: Export recorded JSON summaries (excluding `.pt` checkpoints and TensorBoard logs) into `presentation/assets/act-2/runs/` with `python scripts/collect_run_summaries.py --runs-root <group_dir>`.

## Segmentation & Joined-System Results

Validation scans only (every 10th scan of `subset0`–`subset5`: `54` scans, `77` annotated nodules), the same held-out scans as the classifier. `subset9` has not been used.

- **U-Net training** ([notebooks/04_train_segmentation.ipynb](notebooks/04_train_segmentation.ipynb)): 100 epochs on `subset0`–`subset5`, `best.pt` at epoch 78 by validation Dice on `96 x 96` crops: Dice `0.844`, pixel recall `0.827`, precision `0.861`, nodule hit rate `0.961`, false alarms on empty windows `0.019`.
- **U-Net candidates on whole scans** ([notebooks/05_segmentation_candidates.ipynb](notebooks/05_segmentation_candidates.ipynb)): at threshold `0.5`, **`77/77`** nodules found (recall `1.000`) with `157.5` false candidates per scan (`8,584` candidates in total); thresholds `0.3` / `0.7` give the same recall with `164.3` / `150.9` false candidates per scan. For comparison, `candidates_V2.csv` lists about `856` candidates per scan on these scans and contains `75/77` of the nodules.
- **U-Net + classifier** ([notebooks/06_segmentation_classifier.ipynb](notebooks/06_segmentation_classifier.ipynb)): classifier run `balanced_aug_nonoise_e30_s1` (picked with the Act II validation rule), threshold `0.87` (`<= 4` false positives per scan on its own validation): **`67/77`** nodules found (recall `0.870`) with `4.1` false candidates per scan; at threshold `0.5`: `70/77` (recall `0.909`) with `8.1` per scan. The classifier alone on `candidates_V2.csv` finds `65/77` at `4.0` per scan.

| False positives per scan | 1/8 | 1/4 | 1/2 | 1 | 2 | 4 | 8 | CPM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net + best classifier | 0.351 | 0.519 | 0.636 | 0.688 | 0.766 | 0.857 | 0.909 | 0.675 |
| U-Net + best classifier + flips | 0.506 | 0.584 | 0.675 | 0.701 | 0.831 | 0.883 | 0.935 | 0.731 |
| U-Net + top 3 classifiers | 0.481 | 0.597 | 0.649 | 0.727 | 0.831 | 0.896 | 0.909 | 0.727 |
| U-Net + top 3 classifiers + flips | 0.532 | 0.597 | 0.649 | 0.753 | 0.818 | 0.896 | 0.935 | **0.740** |

Rows show the share of nodules found (sensitivity) at each level. *Flips* average each candidate's score over the cube as is and mirrored along each of its three axes (`scoreCandidatesAllViews`, `FLIP_DIMS`); *top 3 classifiers* average the three best Act II runs by the validation rule (`balanced_aug_nonoise_e30_s1`, `balanced_aug_nonoise_s1`, `balanced_aug_nonoise_s2`). Both need no training; together they raise the CPM from `0.675` to `0.740`, mostly at the strict levels below 1 false positive per scan.

The U-Net is tuned to miss no nodule; the classifier then removes about 97% of its false candidates at the cost of 10 nodules. The threshold was chosen on these same scans, so these numbers are slightly optimistic until the one-time `subset9` test.

## Google Colab Setup

1. Open [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) to stage LUNA16 subsets from Google Drive onto Colab's local SSD (`/content/luna16`), index candidates, and inspect orthogonal CT slices.
2. Open [notebooks/02_train_classifier.ipynb](notebooks/02_train_classifier.ipynb) to stage configurable subsets, warm the local SSD cache, run balanced + augmented smoke tests or CLI ablation presets, verify checkpoint reload parity, and inspect TensorBoard scalars, PR curves, and probability histograms.
3. Open [notebooks/04_train_subsets_0_5.ipynb](notebooks/04_train_subsets_0_5.ipynb) for the full Act II `subset0`–`subset5` workflow: disk-budget gating, per-subset `int16` cache warming, seeded noise-ablation runs, validation FROC evaluation, summary collection, and the one-time `subset9` final test.
3. Open [notebooks/03_segmentation_masks.ipynb](notebooks/03_segmentation_masks.ipynb) to build nodule masks for `subset0`, overlay them on CT slices, and check every annotated scan.
4. Open [notebooks/04_train_segmentation.ipynb](notebooks/04_train_segmentation.ipynb) to build the train/validation segmentation datasets for `subset0`–`subset5`, cache all windows scan by scan, and look at nodule and random samples, then (on a T4 GPU) train the U-Net with Dice loss for 100 epochs, plot the loss, Dice, recall and hit-rate curves, and draw predicted vs true nodule outlines from `best.pt`.
5. Open [notebooks/05_segmentation_candidates.ipynb](notebooks/05_segmentation_candidates.ipynb) to run the trained U-Net over every validation scan (T4 GPU), group its pixels into candidates at thresholds `0.3` / `0.5` / `0.7`, report nodules found and false candidates per scan, list missed nodules, draw found nodules, and write `candidates_val.csv` to the segmentation run folder.
6. Open [notebooks/06_segmentation_classifier.ipynb](notebooks/06_segmentation_classifier.ipynb) (CPU is enough) to pick the best Act II classifier run, score every U-Net candidate with it, compare U-Net only, U-Net + classifier and classifier alone, print a threshold table and the LUNA16 FROC/CPM, compare a top-3 classifier ensemble and test-time flips (scores saved per scan to Drive, so a lost connection loses nothing), and write `nodules_val.csv`. It expects a Drive shortcut to the team's `luna16_runs` folder inside `My Drive/luna16_runs/`.