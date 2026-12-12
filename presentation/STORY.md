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

### Act II — Nodule Classification *(Owner: TBD)*

All placeholders below use `⟦runs/<RUN>/<file>.json → <json.path>⟧`, where `runs/` refers to `presentation/assets/act-2/runs/` and `<RUN>` is filled in only from recorded run JSONs after training.

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| 01 | **The accuracy trap**: an unbalanced classifier scores ⟦runs/<UNBALANCED>/run_summary.json → best.val.accuracy_trap_context.accuracy_pct⟧% accuracy while finding ⟦runs/<UNBALANCED>/run_summary.json → best.val.tp⟧ of ⟦runs/<UNBALANCED>/run_summary.json → best.val.positives⟧ positive validation candidates. | `presentation/assets/act-2/runs/<UNBALANCED>/run_summary.json` — needs a recorded run JSON; the earlier `subset0` runs predate `run_summary.json` (decision pending: re-run on subsets 0–5 or backfill). | Draft |
| 02 | **Balance alone memorizes**: 1:1 class balancing drives training recall to ⟦runs/<BALANCED_ONLY>/run_summary.json → epochs[-1].train.recall⟧ while validation recall collapses to ⟦runs/<BALANCED_ONLY>/run_summary.json → best.val.tp⟧ / ⟦runs/<BALANCED_ONLY>/run_summary.json → best.val.positives⟧. | `presentation/assets/act-2/runs/<BALANCED_ONLY>/run_summary.json` — needs a recorded run JSON; the earlier `subset0` runs predate `run_summary.json` (decision pending: re-run on subsets 0–5 or backfill). | Draft |
| 03 | **Augmentation generalizes**: adding 3D augmentation raises validation per-nodule recall to ⟦runs/<A_S1>/eval_val.json → at_chosen_threshold.nodules.found⟧ / ⟦runs/<A_S1>/eval_val.json → at_chosen_threshold.nodules.total⟧ (V2 candidate-list ceiling ⟦runs/<A_S1>/eval_val.json → at_chosen_threshold.nodules.v2_ceiling⟧). | `presentation/assets/act-2/runs/<A_S1>/eval_val.json` (and noise-ablation comparison vs `<B_S1>` under the pre-registered conclusiveness rule). | Draft |
| 04 | **The honest price**: operating at the validation-chosen threshold costs ⟦runs/<A_S1>/eval_val.json → at_chosen_threshold.fp_per_scan⟧ false positives per scan across the FROC curve ⟦runs/<A_S1>/eval_val.json → froc⟧. | `presentation/assets/act-2/runs/<A_S1>/eval_val.json` (`at_chosen_threshold.fp_per_scan`, `froc` at 0.5/1/2/4/8 FP/scan). | Draft |
| 05 | **The protagonist's verdict on the held-out test set**: on `subset9`, the Act I protagonist nodule verdict is ⟦runs/<SELECTED>/eval_test.json → protagonist.act1_nodule.found⟧ (max score ⟦runs/<SELECTED>/eval_test.json → protagonist.act1_nodule.max_score⟧), alongside overall test nodule recall ⟦runs/<SELECTED>/eval_test.json → at_chosen_threshold.nodules⟧ (no `series_uid` shown). | `presentation/assets/act-2/runs/<SELECTED>/eval_test.json` (`protagonist`, `at_chosen_threshold.nodules`, single `--final-test` pass). | Draft |
| 06 | **One pre-registered failure case**: the largest missed held-out test nodule within the V2 ceiling (or highest-scoring test false positive if none missed) is ⟦runs/<SELECTED>/eval_test.json → failure_case⟧. | `presentation/assets/act-2/runs/<SELECTED>/eval_test.json` (`failure_case`, selected by pre-registered rule §9; no `series_uid`). | Draft |

### Act III — Full-CT Segmentation *(Owner: TBD)*

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| | | | |

---

## Open Decisions *(Not Yet Decided)*
- **Act III ground truth**: LIDC-IDRI radiologist contours vs lung-only / spherical proxy masks vs another target.
- **Presentation time slot**: Total live presentation duration and per-act pacing budget.
- **LinkedIn cut length**: Target duration and aspect/caption format for the short social video cut.
