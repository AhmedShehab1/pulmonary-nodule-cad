# Pulmonary Nodule CAD — Three-Act Story & Visual Contract

## Thesis Candidate
> Almost every candidate in a CT scan is noise; we built the pipeline that turns one real scan into evidence a model can learn from, and we show what it finds and what it misses.

## Narrative Rule
- Follow **one real protagonist nodule** across Acts I, II, and III.
- Select the protagonist by a **pre-registered rule written before inspecting model predictions** (defined explicitly below).
- Pair it with **one real failure case** (false negative or false positive), also selected by an explicit rule written upfront before inspecting Act II test predictions.

### Pre-Registered Protagonist Selection Rule
1. **Validation split (`89` scans)**: Compute `sorted(series_uids)[::10]` over all **888 distinct `series_uid`s in `candidates_V2.csv`** — the exact 89-scan validation split produced by `_split_by_series(..., val_stride=10, is_val=True)` (never the 601-scan subset in `annotations.csv`).
2. **V2 candidate match filter**: Restrict to rows in `annotations.csv` belonging to those 89 validation scans that match at least one `class == 1` candidate row in `candidates_V2.csv` under `_load_candidate_info_list`'s per-axis bounding-box rule (`|cand_coord[i] - ann_coord[i]| ≤ diameter_mm / 4` for `i ∈ {X, Y, Z}`), guaranteeing none of the 20 annotated nodules absent from `candidates_V2.csv` can be selected.
3. **Median diameter target**: Among eligible validation annotations, choose the one minimizing `|diameter_mm - median(all 1,186 annotations.csv diameters)|`, where the dataset-wide median (`6.4336 mm`) is computed directly from `annotations.csv`.
4. **Deterministic tie-breakers**: Break annotation ties by lowest `series_uid` (ASCII lexicographic), then lowest annotation `(coordX, coordY, coordZ)`. If multiple `class == 1` V2 candidates match the winning annotation, select the matched `class == 1` candidate closest in Euclidean distance to the annotation center (breaking ties by lowest candidate `(coordX, coordY, coordZ)`).
5. **Provenance & privacy**: Record `series_uid`, `diameter_mm`, annotation coordinates, matched V2 candidate coordinates, `center_irc`, true unclipped `[min_hu, max_hu]`, and `subsetN.zip` archive name in `presentation/assets/act-1/manifest.json`. Never display `series_uid` or any patient/DICOM identifier on screen.
6. **Act II failure case placeholder**: Reserve `"act2_failure_case": null` in `manifest.json`; do not select a failure case until Act II's selection rule is pre-registered.

## Visual Language
- **Color semantics**: Amber (`#ffb02e`) = nodule / ground truth. Cyan (`#4fd8ff`) = pipeline / model. Grey (`#8d93a3`) = secondary / locked.
- **Redundant non-color cues**: Pair color with shape/stroke differences — e.g., **ring** (ground truth / nodule) vs **bracket** (pipeline / prediction), **solid** vs **dashed** contours.
- **Typography**: `Newsreader` italic (headlines), `Inter` (subtitles/body), `JetBrains Mono` (metrics, formulas, code), with system fallbacks (`Georgia, serif`, `system-ui, sans-serif`, `monospace`).
- **Motion**: Respect `prefers-reduced-motion: reduce` and keyboard toggle `M` (disable camera orbit and dust drift, shorten tweens to final resting state; never exceed 3 flashes/s).
- **Beat density**: **One idea per beat** — at most one headline, one subtitle, and one metric.
- **Shared engine**: All acts import the shared stage, atmosphere, materials, timeline, overlay, input, motion, fallback, and CSS from `presentation/shared/`.

## Real vs Illustration Rule
- Use **real LUNA16 data** whenever an image or number serves as evidence (exported via notebooks and tracked in `presentation/assets/README.md`).
- Use **procedural graphics** only as conceptual metaphor (e.g., candidate point cloud, coordinate lattice, cache ring, split arc).
- Label any procedural medical imagery explicitly as **`illustration`** on screen and in speaker notes.

## Integrity Rules
- **No hand-typed metrics**: Every number on screen or in notes must trace to a repo file, a notebook output, or a cited source.
- **No clinical labels**: Never characterize any nodule clinically (for example, *ground-glass*, *part-solid*, *solid*, *malignant*, or *benign*) on screen or in notes unless it comes directly from a labeled source field we cite. State only what the data gives: `diameter_mm` from `annotations.csv`, HU ranges, and coordinates.
- **Act II metric honesty**: On `candidates_V2.csv`, positive candidate prevalence is **`1,557 / 754,975` ≈ `0.21%`** (`0.2062%`, roughly **`484:1`** negatives to positives). Never headline raw accuracy — report sensitivity (recall), precision / PR-AUC, F1, or FROC on a **patient/series-level split** (`_split_by_series`: 89 validation scans / 799 training scans at `val_stride = 10`). Always state the **V2 recall ceiling** when reporting sensitivity: per the LUNA16 data page (`luna16.grand-challenge.org/Data/`), `candidates_V2.csv` detects `1,166 / 1,186` annotated nodules (~98.3%, vs `1,120 / 1,186` ≈ 94.4% for V1), so the candidate list itself caps recall near 98% for any model that only classifies candidates.
- **Act III ground truth**: State explicitly on screen and in notes what ground-truth mask definition is used before presenting any segmentation or end-to-end scores.

## Credits Slide Requirement
Every public deck cut must include a credits/disclaimer line or slide citing:
- **LUNA16** (`candidates_V2.csv`, `annotations.csv`, 888 CT scans — CC BY 4.0)
- **LIDC-IDRI** (CC BY 3.0)
- **Stevens, Antiga & Viehmann**, *Deep Learning with PyTorch* (Manning), where pipeline patterns or cited benchmarks originate (note: the book's walkthrough uses V1 `candidates.csv`, while our pipeline uses V2 `candidates_V2.csv`)
- **De-identification**: No patient or DICOM identifiers (`series_uid`) displayed on screen (`series_uid` is stored in `presentation/assets/act-1/manifest.json` only)
- Disclaimer: **"Research prototype, not a diagnostic tool."**

---

## Act II Pre-Registration (subsets 0–5 run; written before training)

1. **Held-out test set**: Every scan in `subset9.zip` is strictly held out as the final test set. It must never be used for training, validation, threshold choice, or checkpoint selection. The Act I protagonist scan lives in `subset9` (confirmed in `presentation/assets/act-1/manifest.json` → `protagonist.subset`). This boundary is enforced in code by `HELDOUT_TEST_SUBSETS = ("subset9",)` and `HeldOutLeakError` in `src/pulmonary_cad/data/datasets.py` (tested in `tests/test_heldout_guard.py`). `subset9` may only be staged on disk for the single final-test evaluation pass.
2. **Training data & split**: Subsets 0–5 staged on local disk using `candidates_V2.csv`. The train/validation split stays `_split_by_series(val_stride=10)` computed over the *on-disk* series of subsets 0–5. Exact series and candidate counts per split come from each run's `run_summary.json` (`data.train` / `data.val`). (Note: Act I's `89 val / 799 train` describes the full 888-scan split across all 10 subsets, not this subsets 0–5 run.)
3. **Training configurations** (identical except Gaussian noise):
   - **(a) Balanced + full augmentation (with noise)**: `--balance-ratio 1 --augmented` (`flip=True`, `offset=0.1`, `scale=0.2`, `rotate=True`, `noise=25.0` HU).
   - **(b) Balanced + augmentation without noise**: `--balance-ratio 1 --augmented --augment-noise 0.0`.
   - **Shared settings**: `--epoch-size 50000 --epochs 15 --batch-size 64 --lr 0.001 --momentum 0.9 --checkpoint-metric f1`.
   - **Seeds**: Seed `1` (required) and seed `2` (if runtime permits) per config. Best checkpoint (`checkpoints/best.pt`) is selected by validation F1 at threshold `0.5`.
4. **Headline metrics**:
   - Per-nodule recall at the chosen threshold (`found / total`), always stated alongside the V2 candidate-list ceiling for the same split.
   - False positives per scan (`fp_per_scan`).
   - Candidate-level recall and precision.
   - FROC points: recall at `0.5`, `1`, `2`, `4`, and `8` FP/scan.
   - Raw accuracy never appears alone as a headline metric; it may appear only inside `accuracy_trap_context` directly alongside recall.
5. **Nodule matching rule**: An annotated nodule (`annotations.csv` row) counts as found at threshold `t` if any `class == 1` candidate in `candidates_V2.csv` from the same scan satisfying `|cand_coord[i] - ann_coord[i]| ≤ diameter_mm / 4` for `i ∈ {X, Y, Z}` scores strictly above `t` (`score > t`).
6. **Threshold selection rule**: On validation, choose the lowest threshold `t` (drawn from validation negative scores, or `0.0` if the budget covers all negatives) such that the number of validation negatives with `score > t` is at most `floor(4 × n_val_scans)`. This achieves the highest validation recall at `≤ 4` FP/scan. Apply the exact same threshold `t` unchanged to the held-out test set.
7. **Test checkpoint selection rule**: Among completed runs in experiment group `act2_subsets0-5`, select the single checkpoint with the highest validation per-nodule recall at its chosen threshold. Tie-breakers in order: (1) higher validation candidate recall, (2) lower validation FP/scan, (3) lexicographically smallest `run_name`. Exactly one checkpoint is evaluated on `subset9`, exactly once, using `--final-test`.
8. **Conclusiveness rule**: A difference between configs (a) and (b) is called real only if it exceeds the seed-to-seed spread of both configs on the same metric. With only one seed per config, or a difference within one nodule, report the comparison as "not conclusive".
9. **Failure case selection rule (Beat 6)**:
   - Among held-out test nodules within the V2 candidate-list ceiling (having at least one matching `class == 1` candidate) that are missed at the chosen threshold, select the one with the largest `diameter_mm`. Tie-breakers: lowest scan ordinal (0-based index in sorted `subset9` `series_uid`s), then lowest `(coordX, coordY, coordZ)`.
   - If zero test nodules within the V2 ceiling are missed, fall back to the highest-scoring test false positive. Tie-breakers: lowest scan ordinal, then lowest `(coordX, coordY, coordZ)`.
   - Record the selected case in `eval_test.json → failure_case` without any `series_uid`.
10. **Protagonist verdict**: Read from `eval_test.json → protagonist`. Display candidate/nodule scores and verdict only; never display `series_uid`.

---

## Final test (locked)

- **Date**: `2026-12-12` (`2026-12-12T22:43:06.594050+00:00` UTC; `eval_test.json → created_utc`).
- **Selected run & checkpoint**: `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1`, checkpoint `checkpoints/best.pt` (epoch `21`, SHA-256 `376e81b5c16bf7a73294afca3e5738bf74da8d2a73949f1a5d09c403fb522619`, git commit `51c8a7b37a4ecabc2e8c34f11a3f6f07c983841f`, `final_test: true`).
- **Pre-registered ranking rule as applied (`STORY.md` §7)**: All 7 completed runs in `act2_subsets0-5` were ranked on the `54`-scan validation split (`77` annotated nodules, V2 ceiling `75`, `109` positive / `46,128` negative candidates) by `(-val_nodule_recall, -val_candidate_recall, val_fp_per_scan, run_name)` at each run's `≤ 4` FP/scan threshold (every value from `presentation/assets/act-2/runs/<run>/eval_val.json`):

| Rank | Run | Val Nodules (Ceil 75) | Val Cand. Recall | Val FP/scan | Chosen Threshold |
| --- | --- | --- | --- | --- | --- |
| **1 (selected)** | `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1` | **65/77** (0.8442; 86.7% ceil) | **0.8624** (94/109) | 4.00 | `0.8744633793830872` |
| 2 | `2026-12-12_15.02.18_balanced_aug_nonoise_s1` | 64/77 (0.8312; 85.3% ceil) | 0.8349 (91/109) | 4.00 | `0.9497148394584656` |
| 3 | `2026-12-12_15.48.35_balanced_aug_nonoise_s2` | 64/77 (0.8312; 85.3% ceil) | 0.8349 (91/109) | 4.00 | `0.9006050229072571` |
| 4 | `2026-12-12_15.24.17_balanced_aug_s2` | 62/77 (0.8052; 82.7% ceil) | 0.7798 (85/109) | 4.00 | `0.8737778067588806` |
| 5 | `2026-12-12_14.37.07_balanced_aug_s1` | 60/77 (0.7792; 80.0% ceil) | 0.8073 (88/109) | 4.00 | `0.9136270880699158` |
| 6 | `2026-12-12_21.21.10_balanced_only_s1` | 48/77 (0.6234; 64.0% ceil) | 0.5688 (62/109) | 4.00 | `0.019394593313336372` |
| 7 | `2026-12-12_21.00.32_unbalanced_baseline_s1` | 0/77 (0.0000; 0.0% ceil) | 0.0000 (0/109) | 4.00 | `0.001832319307141006` |

- **Threshold and source**: `0.8744633793830872`, taken unchanged from `presentation/assets/act-2/runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_val.json → chosen_threshold.value` (`eval_test.json → chosen_threshold.source: "validation:eval_val.json"`, lowest validation threshold keeping `FP ≤ floor(4 × 54) = 216`).
- **Held-out test split (`subset9`)**: `88` scans, `75,924` V2 candidates (`144` positives, `75,780` negatives), `105` annotated nodules (`101` within V2 candidate-list ceiling; `eval_test.json → data`, `at_chosen_threshold.nodules`).
- **Headline results at validation-fixed threshold (`0.8744633793830872`)** (`presentation/assets/act-2/runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json`):
  - **Per-nodule recall**: **`96 / 105`** (`91.4%` overall; V2 ceiling **`101`**, **`95.0%`** within ceiling, exact `0.9505`; `at_chosen_threshold.nodules`).
  - **False positives per scan**: **`4.18` FP/scan** (`368 / 88 = 4.1818`; `at_chosen_threshold.fp_per_scan`, `confusion.fp`).
  - **Candidate-level metrics**: recall **`0.944`** (`136 / 144`, `TP=136, FN=8, FP=368, TN=75,412`), precision **`0.270`** (`0.2698`), F1 **`0.420`** (`0.4198`), ROC-AUC **`0.9982`** (`at_chosen_threshold`, `auc`).
- **Held-out test FROC points** (`eval_test.json → froc`):
  - *Threshold note*: Test FROC points use thresholds read from the test score curve to hit each exact target FP/scan budget (`floor(target × 88)`), whereas the headline results above use the single validation-fixed threshold (`0.8744633793830872`) unchanged.

| Target FP/scan | Test-Curve Threshold | FP (`88` scans) | Candidate Recall (`144` pos) | Nodules Found (`105` total, ceil `101`) | Nodule Recall |
| --- | --- | --- | --- | --- | --- |
| `0.5` | `0.999209` | `44` | `0.688` (`0.6875`) | `68 / 105` | `0.648` (`0.6476`) |
| `1.0` | `0.996404` | `88` | `0.757` (`0.7569`) | `74 / 105` | `0.705` (`0.7048`) |
| `2.0` | `0.973691` | `176` | `0.861` (`0.8611`) | `86 / 105` | `0.819` (`0.8190`) |
| `4.0` | `0.890431` | `352` | `0.924` (`0.9236`) | `93 / 105` | `0.886` (`0.8857`) |
| `8.0` | `0.607684` | `704` | `0.972` (`0.9722`) | `99 / 105` | `0.943` (`0.9429`) |

- **Protagonist verdict** (`eval_test.json → protagonist`; no `series_uid` displayed): Act I protagonist nodule (`6.39 mm` diameter, `6.3920 mm`) is **found** (`found: true`) with max score **`0.949`** (`0.948962 > 0.874463`). Across the protagonist scan (`513` candidates, `9` positives), all `9/9` annotated nodules are found with `8` false positives at the validation-fixed threshold.
- **Failure case** (`eval_test.json → failure_case`, pre-registered rule §9; no `series_uid` displayed): **Missed `5.0 mm` nodule** (`4.9978 mm` diameter, `kind: "false_negative"`, `selection_rule: "largest_missed_nodule_within_v2_ceiling"`), `subset9` scan ordinal `84`, center `[97.23149359, -114.9186955, -134.8731105]` mm, `1` matched positive V2 candidate, max score **`0.327`** (`0.326835` vs threshold `0.874463`) — the largest missed nodule within the V2 ceiling.
- **Post-test rule**: `subset9` has been evaluated **once** and is **locked** (never re-run the test or change the selected checkpoint or threshold). **Any later change is reported as post-test.**

---

## Beat Tables

### Act I — The Data Refinery (`act-1-data-refinery/`)

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| 01 | Raw LUNA16 MetaIO scans (888 scans, 10 subsets) enter the refinery to become `(1, 32, 48, 48)` tensors. | LUNA16 data spec; `src/pulmonary_cad/data/ct.py`; `notebooks/01_data_exploration.ipynb` (subset0 = 89 scans) | Verified |
| 02 | Almost every voxel and candidate is noise — only 1,557 of 754,975 V2 candidates (0.2062%) are positive, and several can hit one nodule. | Real `candidates_V2.csv` (754,975 / 1,557 / 888 series) & `annotations.csv` (1,186 / 601 series); LUNA16 data page (1,166/1,186 ≈ 98.3% V2 ceiling); Stevens et al. Ch. 10 (99.9999%); protagonist candidate cloud exported by `scripts/export_story_assets.py` to `presentation/assets/act-1/beat02_candidates.json` (procedural fallback when unpopulated) | Verified |
| 03 | `candidates_V2.csv` (754,975 rows) and `annotations.csv` (1,186 annotated nodules) are stitched by a per-axis `Δ ≤ diameter/4` box check. | `src/pulmonary_cad/data/datasets.py` (`_load_candidate_info_list`, `lru_cache(maxsize=4)`); real `candidates_V2.csv` & `annotations.csv` | Verified |
| 04 | Clipping CT intensities to `[-1000, +1000]` HU removes out-of-FOV markers and bone/metal glare while preserving soft tissue. | `src/pulmonary_cad/data/ct.py:34` (`ct_a.clip(-1000, 1000, ct_a)`); protagonist axial raw (`[-3024, +3071]` HU) and clipped (`[-1000, +1000]` HU) slices exported by `scripts/export_story_assets.py` to `presentation/assets/act-1/` (`manifest.json`), falling back cleanly to a labeled procedural illustration when unpopulated | Verified |
| 05 | Patient millimeter coordinates (`_xyz`, LPS) map to anisotropic voxel indices (`_irc`) via origin, spacing, and direction cosines. | `src/pulmonary_cad/data/coordinates.py` (`xyz2irc`, `irc2xyz`); `tests/test_coordinates.py` | Verified |
| 06 | `LunaDataset` crops a clamped `(1, 32, 48, 48)` float32 patch around each candidate and returns `(candidate_t, pos_t, series_uid, center_irc)`. | `src/pulmonary_cad/data/datasets.py:310-338`; protagonist 8-slice crop atlas exported by `scripts/export_story_assets.py` to `presentation/assets/act-1/beat06_crop_atlas.png` (`manifest.json`), with procedural fallback when unpopulated | Verified |
| 07 | Two-tier caching (`_get_ct_cached` `lru_cache(maxsize=1, typed=True)` + gzip `FanoutCache` in scope `luna_raw_candidates__candidates_V2`) cuts candidate read latency from `59.59 ms` cold (`285.44 ms` uncached shuffled) to `0.29 ms` warm (~209× cold→warm, ~1,001× vs uncached shuffled). | `src/pulmonary_cad/data/cache.py`; `datasets.py`; `prepcache.py`; `scripts/benchmark_cache.py`; `presentation/benchmarks/benchmark_cache_v2_result.json` (200 V2 candidates, 10 `subset0` scans, Colab SSD) | Verified |
| 08 | Validation holds out every 10th CT scan (`sorted(series_uids)[::10]`: 89 val / 799 train; 28 of 888 scans shown) so no patient/scan leaks across train and validation. | `src/pulmonary_cad/data/datasets.py` (`_split_by_series`); `tests/test_checkpoints_and_tb.py` | Verified |
| 09 | Act I is complete; Acts II (Classification) and III (Full-CT Segmentation) remain locked portals with zero fabricated metrics. | Act I scope boundary | Verified |

> *Note on Beat 07*: The recorded latency numbers above were measured on the pre-Act II float32 pickle cache (`luna_raw_candidates__candidates_V2`). Act II switches to the compressed `int16` HU cache scope (`luna_raw_candidates_i16__candidates_V2`); re-run `scripts/benchmark_cache.py` before re-verifying Beat 07.

### Act II — Nodule Classification *(subsets 0–5 trained; `subset9` final test locked)*

All recorded paths below are under `presentation/assets/act-2/runs/`. Unless noted otherwise, per-nodule counts are evaluated on the `54`-scan validation split (`77` annotated nodules, V2 candidate-list ceiling `75`, `109` positive candidates) at each run's `≤ 4` FP/scan validation threshold, or on the locked `88`-scan `subset9` test split (`105` annotated nodules, V2 ceiling `101`, `144` positive candidates) at the validation-fixed threshold (`0.874463`).

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| 01 | **The accuracy trap**: an unbalanced classifier scores `99.76%` validation accuracy (at `t = 0.5`) while finding `0/77` validation nodules (V2 ceiling `75`; `0/109` positive candidates — still `0/77` at `4.00` FP/scan, `99.30%` accuracy). | `2026-12-12_21.00.32_unbalanced_baseline_s1/run_summary.json` (`best.val.accuracy_trap_context.accuracy_pct = 99.7643`, `best.val.tp = 0/109`); `2026-12-12_21.00.32_unbalanced_baseline_s1/eval_val.json` (`at_threshold_0_5`, `at_chosen_threshold`) | Verified |
| 02 | **Balance alone**: 1:1 class balancing breaks the zero-recall trap and finds `48/77` validation nodules (`62.3%` overall, `64.0%` within V2 ceiling `75`; candidate recall `0.569` at `4.00` FP/scan), while memorizing training crops (`99.93%` train recall by epoch 10) and missing 27 in-ceiling nodules. | `2026-12-12_21.21.10_balanced_only_s1/eval_val.json` (`at_chosen_threshold.nodules = 48/77`, `v2_ceiling = 75`, `candidate_recall = 0.5688`, `fp_per_scan = 4.0`); `2026-12-12_21.21.10_balanced_only_s1/run_summary.json` (`best.epoch = 9`, `epochs[-1].train.recall = 0.9993`) | Verified |
| 03 | **Augmentation**: adding 3D augmentation without Gaussian noise lifts validation recall to `64/77` nodules (`83.1%` overall, `85.3%` within V2 ceiling `75`; candidate recall `0.835`) on both seeds (`s1` and `s2`), versus `60/77` (`s1`) and `62/77` (`s2`) with `25.0` HU noise. | `2026-12-12_15.02.18_balanced_aug_nonoise_s1/eval_val.json` (`64/77`, `0.8349`); `2026-12-12_15.48.35_balanced_aug_nonoise_s2/eval_val.json` (`64/77`, `0.8349`); `2026-12-12_14.37.07_balanced_aug_s1/eval_val.json` (`60/77`, `0.8073`); `2026-12-12_15.24.17_balanced_aug_s2/eval_val.json` (`62/77`, `0.7798`) | Verified |
| 04 | **Small data misled us**: in an earlier `subset0` pilot (author notes only, without a recorded JSON), Gaussian noise looked better by 1 positive out of 17; on subsets 0–5 (`77` nodules, `109` positives), both seeds favor no noise (`64/77` & `64/77` vs `60/77` & `62/77`; candidate recall `0.835` & `0.835` vs `0.807` & `0.780`), exceeding both configs' seed-to-seed spread (§8). | Earlier `subset0` pilot: author notes only (no recorded JSON). Subsets 0–5: `2026-12-12_15.02.18_balanced_aug_nonoise_s1/eval_val.json`, `2026-12-12_15.48.35_balanced_aug_nonoise_s2/eval_val.json`, `2026-12-12_14.37.07_balanced_aug_s1/eval_val.json`, `2026-12-12_15.24.17_balanced_aug_s2/eval_val.json` | Verified (subsets 0–5 JSONs; `subset0` pilot unrecorded) |
| 05 | **Longer training plateaus**: extending no-noise training to `30` epochs peaks at epoch `21` (`best.val.f1 = 0.2927`, `auc = 0.9929`) and reaches `65/77` validation nodules (`84.4%` overall, `86.7%` within V2 ceiling `75`; candidate recall `0.862` at `4.00` FP/scan) — only `+1` nodule over 15 epochs. | `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/run_summary.json` (`config.epochs = 30`, `best.epoch = 21`, `best.val`); `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_val.json` (`at_chosen_threshold`) | Verified |
| 06 | **The honest cost**: catching most nodules costs false alarms per scan — `4.00` FP/scan (`216` FP, precision `0.303`) on validation (`65/77`) and `4.18` FP/scan (`368` FP, precision `0.270`) on `subset9` (`96/105`) at fixed `t = 0.874463`, with the full validation and test FROC trade-off below. | `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_val.json` (`at_chosen_threshold`, `froc`); `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json` (`at_chosen_threshold`, `froc`) | Verified |
| 07 | **Held-out verdict**: on locked `subset9` (`88` scans), the selected model finds `96/105` nodules (`91.4%` overall, `95.0%` within V2 ceiling `101`; candidate recall `0.944`, `4.18` FP/scan, AUC `0.9982`) and finds the Act I protagonist nodule (`6.39 mm`) with score `0.949` (`> 0.874463`). | `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json` (`at_chosen_threshold`, `auc`, `protagonist.act1_nodule`; single `--final-test` pass; no `series_uid`) | Verified |
| 08 | **Failure case**: the largest missed held-out nodule within the V2 ceiling (rule §9) is a `5.0 mm` (`4.9978 mm`) nodule in `subset9` scan ordinal `84` that scored `0.327` (below threshold `0.874463`, `1` matched positive V2 candidate). | `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json` (`failure_case`; no `series_uid`) | Verified |

#### Beat 06 FROC Reference Tables (`2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1`)

Each FROC row reads its threshold from that split's own score curve to match the target FP/scan budget (`floor(target × n_scans)`), while the headline operating point fixes `t = 0.8744633793830872` from validation (`eval_val.json → chosen_threshold.value`).

**Validation FROC** (`eval_val.json → froc`; `54` scans, `77` nodules, V2 ceiling `75`, `109` positives):

| Target FP/scan | Val-Curve Threshold | FP (`54` scans) | Candidate Recall (`109` pos) | Nodules Found (`77` total, ceil `75`) | Nodule Recall |
| --- | --- | --- | --- | --- | --- |
| `0.5` | `0.999214` | `27` | `0.587` (`0.5872`) | `45 / 77` | `0.584` (`0.5844`) |
| `1.0` | `0.997240` | `54` | `0.651` (`0.6514`) | `49 / 77` | `0.636` (`0.6364`) |
| `2.0` | `0.980395` | `108` | `0.771` (`0.7706`) | `57 / 77` | `0.740` (`0.7403`) |
| `4.0` | `0.874463` | `216` | `0.862` (`0.8624`) | `65 / 77` | `0.844` (`0.8442`) |
| `8.0` | `0.563017` | `432` | `0.927` (`0.9266`) | `69 / 77` | `0.896` (`0.8961`) |

**Held-out Test FROC** (`eval_test.json → froc`; `88` scans, `105` nodules, V2 ceiling `101`, `144` positives):

| Target FP/scan | Test-Curve Threshold | FP (`88` scans) | Candidate Recall (`144` pos) | Nodules Found (`105` total, ceil `101`) | Nodule Recall |
| --- | --- | --- | --- | --- | --- |
| `0.5` | `0.999209` | `44` | `0.688` (`0.6875`) | `68 / 105` | `0.648` (`0.6476`) |
| `1.0` | `0.996404` | `88` | `0.757` (`0.7569`) | `74 / 105` | `0.705` (`0.7048`) |
| `2.0` | `0.973691` | `176` | `0.861` (`0.8611`) | `86 / 105` | `0.819` (`0.8190`) |
| `4.0` | `0.890431` | `352` | `0.924` (`0.9236`) | `93 / 105` | `0.886` (`0.8857`) |
| `8.0` | `0.607684` | `704` | `0.972` (`0.9722`) | `99 / 105` | `0.943` (`0.9429`) |

### Act III — Full-CT Segmentation *(Owner: TBD)*

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| | | | |

---

## Open Decisions *(Not Yet Decided)*
- **Act III ground truth**: LIDC-IDRI radiologist contours vs lung-only / spherical proxy masks vs another target.
- **Presentation time slot**: Total live presentation duration and per-act pacing budget.
- **LinkedIn cut length**: Target duration and aspect/caption format for the short social video cut.
