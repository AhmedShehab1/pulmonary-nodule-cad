# Pulmonary Nodule CAD — Story & Visual Contract

> **Current presentation: `story/`** (one continuous deck, see [The story deck](#the-story-deck-story)). `act-1-data-refinery/` and `act-2-verdict/` are the earlier three-act version. They still build and are kept for reference; their beat tables below describe them, not the new deck. The integrity rules apply to both.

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
- Label any procedural medical imagery explicitly as **`illustration`** on screen and in speaker notes. (The story deck contains none.)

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
- **De-identification**: No patient or DICOM identifiers (`series_uid`) displayed on screen (`series_uid` is stored in `presentation/assets/act-1/manifest.json` and `presentation/assets/act-2/crops/manifest.json` only, never in deck payloads or single-file HTML bundles)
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

## Act III Pre-Registration (joined system; written before `subset9` is touched)

1. **System**: `NoduleUNet2D` proposes candidates on whole scans; the Act II classifiers score them. No candidate list is read. The Act II classifiers are used exactly as trained; none is retrained or re-selected.
2. **Ground truth for segmentation**: LUNA16 gives a centre and a diameter, not outlines. The mask is a **ball of the annotated diameter** (`src/pulmonary_cad/data/masks.py`). Dice therefore measures overlap with a ball, never with a radiologist's contour, and must be described that way.
3. **U-Net training**: subsets 0-5, same patient split as Act II (`480` train / `54` validation scans), notebook 04 settings (`100` epochs, batch `16`, Adam `1e-3`, Dice loss, `best.pt` by validation Dice), seeds `0` and `1`. The run with the higher `selected_variant` validation CPM goes to the test; ties go to seed `0`.
4. **Candidate threshold**: U-Net probability `>= 0.5`, fixed.
5. **Scoring variants**: best classifier, best classifier + flips, top 3 classifiers, top 3 + flips, with the ranking of Act II section 7. The variant with the highest validation CPM is selected; ties go to the simpler one.
6. **Operating threshold**: the lowest score threshold on validation with at most `floor(4 x n_val_scans)` false alarms, applied unchanged to the test.
7. **Hit rule**: LUNA16 rule, a candidate within the nodule's radius. This is looser than Act II's `diameter / 4` box match between two lists, so the Act II and Act III counts are not the same measurement and any side-by-side must say so.
8. **Final test**: one run, all checkpoints frozen by SHA-256, `scripts/evaluate_joined_system.py --split test --final-test --settings-from joined_val.json`. The script refuses a second run. `subset9` was already used once for the Act II classifier; the joined system is a different system, and nothing in it was chosen using that result.
9. **Failure case**: the largest missed test nodule (ties: scan ordinal, then centre).
10. **Reported whatever the outcome**, next to the validation numbers. CPM is computed with our own code and without LUNA16's excluded-findings list, so it is not a leaderboard score.

**Amendment 1** (2026-12-24, written after seeing the validation result of seed `0` and before `subset9` was staged or evaluated by the joined system). Seed `0` reaches `70/77` validation nodules on whole scans, while an earlier run with the same settings (notebook 05) printed `77/77`. Single runs of this U-Net therefore vary too much to pick one and hope. Rule 3 is extended: besides seed `0` alone and seed `1` alone, the scout may be **both U-Nets together**, where a voxel's probability is the `mean` or the `max` of the two. The four options are compared on validation with rule 5, the highest `selected_variant` CPM goes to the test, and ties go to the simpler option (one network before two, seed `0` before `1`, `mean` before `max`). Everything else stays as written above.

**Choice made on validation** (2026-12-24, committed before `subset9` was staged for the joined system; `54` scans, `77` nodules, from each option's `joined_val.json`):

| Scout | Nodules reached by the scout | False spots per scan | Nodules found by the system at `<= 4` false alarms per scan | CPM |
| --- | --- | --- | --- | --- |
| Seed `0` | `70 / 77` | `179` | `65 / 77` | `0.7124` |
| Seed `1` | `71 / 77` | `189` | `66 / 77` | `0.7180` |
| **Both, `mean` (selected)** | **`71 / 77`** | **`130`** | **`66 / 77`** | **`0.7217`** |
| Both, `max` | `70 / 77` | `296` | `65 / 77` | `0.7032` |

Every option selected the scoring variant `top3_classifiers_flips`. Frozen for the test: scout `mean` of seeds `0` and `1`, U-Net threshold `0.5`, `top3_classifiers_flips`, score threshold `0.7673` (exact value in `joined_val.json`).

**Amendment 2** (2026-12-24, written before `subset9` was evaluated by the joined system: the test job was stopped while it was still unpacking the archive, with no scan processed and no result seen). The checkpoint of the earlier December run (`2026-12-17_14.10.54_subsets0-5`, seed `0`, trained by Ziad; `best.pt` SHA-256 `caf613fa0371879a…`) became available after the choice above. Its settings and training code are identical to seeds `0` and `1`, and its saved candidate list reproduces `77 / 77` validation nodules with our scoring code. It would be wrong to leave a finished run of the same experiment out, so two options are added to rule 3 before either is evaluated with the joined system: the **December run alone**, and the **`mean` of all three U-Nets**. They compete with the four options above under the same rule: highest `selected_variant` validation CPM, ties to the option with fewer networks. The choice above is replaced if one of them wins.

| Added option | Nodules reached by the scout | False spots per scan | Nodules found by the system at `<= 4` false alarms per scan | CPM |
| --- | --- | --- | --- | --- |
| **December run alone (selected)** | **`77 / 77`** | **`158`** | **`69 / 77`** | **`0.7403`** |
| All three, `mean` | `72 / 77` | `117` | `67 / 77` | `0.7273` |

**Final choice** (committed before the test was started again): the **December run alone**, which replaces the pair. It also selected `top3_classifiers_flips`. Frozen: U-Net threshold `0.5`, `top3_classifiers_flips`, score threshold `0.7638` (exact value in its `joined_val.json`).

Reported with the result: three identical trainings reached `77`, `70` and `71` validation nodules. Picking the best of them on validation makes its validation numbers optimistic; only the test number is unbiased.

---

## Act III Final test (locked)

<!-- results:act3 -->
- **Date**: `2026-12-24T07:48:56.950504+00:00`, git commit `bab91f3fbc3661cf1200455348d34cf52dc9b6d0`, `final_test: true`.
- **Scout**: `2026-12-17_14.10.54_subsets0-5` (`best.pt` SHA-256 `caf613fa0371879a…`); U-Net threshold `0.5`.
- **Judge**: `2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1`, `2026-12-12_15.02.18_balanced_aug_nonoise_s1`, `2026-12-12_15.48.35_balanced_aug_nonoise_s2`; variant `top3_classifiers_flips`.
- **Score threshold**: `0.7637991905212402`, from validation, unchanged.
- **Nodules found**: **`100 / 105 (95.2%)`** at **`4.50`** false alarms per scan (`396` on `88` scans).
- **Scout alone**: reaches `104 / 105 (99.0%)` with `177.4` false spots per scan.
- **CPM**: `0.7782` (own code, without LUNA16's excluded findings; not a leaderboard score).
- **Protagonist scan**: `82` spots become `15`; `9 / 9` annotated nodules found, `6` false alarms.
- **Failure case** (largest missed nodule): `6.7 mm`, scan ordinal `58`, reached by the scout: `true`.
- `subset9` has now been used once by the classifier and once by the joined system. Any later change is reported as post-test.
<!-- /results:act3 -->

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
| 09 | Act I is complete; Act II (`act-2-verdict/`) is complete (without quoting Act II numbers here), and Act III (Full-CT Segmentation) remains locked. | Act I scope boundary; `act-1-data-refinery/src/beats/09-cliffhanger.js` | Verified |

> *Note on Beat 07*: The recorded latency numbers above were measured on the pre-Act II float32 pickle cache (`luna_raw_candidates__candidates_V2`). Act II switches to the compressed `int16` HU cache scope (`luna_raw_candidates_i16__candidates_V2`); re-run `scripts/benchmark_cache.py` before re-verifying Beat 07.

### Act II — The Verdict (`act-2-verdict/`)

All recorded paths below are under `presentation/assets/act-2/` (`runs/`, `curves/`, `crops/`). Unless noted otherwise, per-nodule counts are evaluated on the `54`-scan validation split (`77` annotated nodules, V2 candidate-list ceiling `75`, `109` positive candidates) at each run's `≤ 4` FP/scan validation threshold, or on the locked `88`-scan `subset9` test split (`105` annotated nodules, V2 ceiling `101`, `144` positive candidates) at the validation-fixed threshold (`0.874463`). Every on-screen number is read dynamically at runtime/build time from these files; `crops/manifest.json` is never loaded by the deck or offline bundle.

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| 01 | **Title (`Act II — The Verdict`)**: the Act I protagonist MIP glass tensor cube enters `NoduleClassifier3D` (`222,220` trainable parameters) to answer one question per candidate: nodule or not? | `crops/beat07_protagonist_crop_atlas.png`; `crops/act2_crops.json`; `runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/run_summary.json` (`config.conv_channels = 8` → `222,220` params counted from `src/pulmonary_cad/models/classifier.py`, cross-checked against `ClassifierTrainingApp` training log `trainable_params=222220`) | Verified |
| 02 | **The accuracy trap**: predicting negative on all `46,237` validation candidates scores `99.76%` accuracy at `t = 0.5` while finding `0/77` validation nodules (V2 ceiling `75`; `0/109` positive candidates — still `0/77` at `4.00` FP/scan, `99.30%` accuracy). | `runs/2026-12-12_21.00.32_unbalanced_baseline_s1/run_summary.json` (`best.val.accuracy_trap_context.accuracy_pct = 99.7643`); `runs/2026-12-12_21.00.32_unbalanced_baseline_s1/eval_val.json` (`at_threshold_0_5`, `at_chosen_threshold`) | Verified |
| 03 | **Balance alone**: 1:1 class balancing breaks the zero-recall trap and lights `48/77` validation nodules `@ ≤4 false alarms/scan` (`62.3%` overall, `64.0%` within ceiling `75`; candidate recall `0.569` at `4.00` FP/scan), while per-epoch ribbons show train recall (`per candidate @ 0.5`) climbing to `99.9%` vs validation stalling at `46.8%` (best epoch `9`). | `runs/2026-12-12_21.21.10_balanced_only_s1/{run_summary,eval_val}.json`; `curves/2026-12-12_21.21.10_balanced_only_s1.json` (`epochs[0..9].{train,val}.recall`) | Verified |
| 04 | **Augmentation**: 3-axis flips, in-plane (transverse) rotation, `0.8–1.2×` per-axis scale (`augment_scale=0.2`), and `±10%` half-width shift (`augment_offset=0.1` in `affine_grid` units, ≈ `±2.4` voxels across `48`) generalize to `64/77` nodules on both no-noise seeds (`s1`, `s2`; V2 ceiling `75`); notes cite `30`-epoch plateau at best epoch `21` (`65/77`) and `25` HU noise (`60/77`, `62/77`). | `crops/beat07_protagonist_crop_atlas.png`; `runs/2026-12-12_15.02.18_balanced_aug_nonoise_s1/{run_summary,eval_val}.json`; `runs/2026-12-12_15.48.35_balanced_aug_nonoise_s2/eval_val.json`; `runs/2026-12-12_14.37.07_balanced_aug_s1/{run_summary,eval_val}.json`; `runs/2026-12-12_15.24.17_balanced_aug_s2/eval_val.json`; `runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/{run_summary,eval_val}.json`; `src/pulmonary_cad/data/augmentation.py` | Verified |
| 05 | **Small data misled us**: two separately labeled groups (no shared scale, no crossing lines; noise = outlined bars, no noise = filled cyan bars in both groups) — on `subset0` (`14/17` noise vs `13/17` no noise, unit `"positive candidates @ t=0.5 (pilot, not recorded)"`), noise looked ahead by 1 positive candidate; across `subsets 0–5` (`54` val scans, unit `"nodules @ ≤4 false alarms/scan"`), both seeds favor no noise (`64, 64 / 77` vs `60, 62 / 77`; candidate recall `0.835, 0.835` vs `0.807, 0.780`, exceeding seed spread per §8). Subtitle: *"On subset0 noise looked better; on subsets 0–5 both seeds favor no noise. Small but consistent."* | `subset0`: author pilot notes (**pilot, not recorded** — no JSON). `subsets 0–5`: four `eval_val.json` files (`balanced_aug_nonoise_{s1,s2}`, `balanced_aug_{s1,s2}`) | Verified (subsets 0–5 JSONs; `subset0` pilot not recorded) |
| 06 | **The honest cost**: FROC trade-off across `0.5–8` false alarms/scan (log scale; y axis = nodules found as a percentage, ticks from `50%` to `100%` so the truncated start is explicit; legend: solid = held-out test `/105`, dashed = validation `/77`; both candidate-list ceilings, test `101/105` and validation `75/77`, are stated in the caption) — the `96/105` point is labeled "fixed threshold from validation"; operating at the validation-fixed threshold (`0.874463`) costs `4.00` FP/scan on validation (`65/77`) and `4.18` FP/scan on held-out `subset9` (`96/105`). | `runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_val.json` (`at_chosen_threshold`, `froc`); `runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json` (`at_chosen_threshold`, `froc`) | Verified |
| 07 | **The held-out verdict**: on `subset9` (`88` unseen scans), the model finds `96 of 105` nodules (headline *"96 of 105 nodules."*; `95.0%` within the `101/105` V2 candidate ceiling; candidate recall `0.944`, `4.18` FP/scan, AUC `0.9982`); the real Act I nodule crop (on screen: *"The Act I nodule"*, `6.4 mm`; reduced bloom, no nodule key light, so the CT texture is visible) rises to `0.949`, crosses `0.874`, and locks solid amber (scan also has `8` false alarms at threshold). | `runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json` (`data`, `at_chosen_threshold`, `protagonist`, `auc`); `crops/act2_crops.json`; `crops/beat07_protagonist_crop_atlas.png` (no `series_uid`) | Verified |
| 08 | **What it missed**: the pre-registered failure case (largest reachable miss within the `101`-nodule ceiling, `subset9` scan ordinal `84`, `5.0 mm`) stops at `0.327` (`score 0.33`), below `0.874`, framed by a dashed amber ring; notes record the untested observation that later slices include bright tissue up to `+1,000` HU at one edge. | `runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json` (`failure_case`); `crops/act2_crops.json`; `crops/beat08_failure_crop_atlas.png` (no `series_uid`) | Verified |
| 09 | **Handoff**: Act I lit (amber), Act II lit (cyan, locked on `subset9`), Act III locked (grey), with LUNA16 (CC BY 4.0), LIDC-IDRI (CC BY 3.0), and `"Research prototype, not a diagnostic tool."` | `runs/2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json`; `STORY.md` Credits Slide Requirement | Verified |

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

### Act III — Full-CT Segmentation

Told in the story deck, scenes 14-19. Ground truth is the ball mask described in the Act III pre-registration.

---

## The Story Deck (`story/`)

One continuous film about one real patient: the pre-registered protagonist nodule is hunted from the raw scan to the final answer. The two networks have one plain name each, used everywhere: the U-Net is **the scout** (where to look) and the 3D CNN is **the judge** (is it a nodule). The scene list is in [`story/STORYBOARD.md`](../story/STORYBOARD.md).

**Two layers.** The film shows a full-screen place and a few words. Behind every scene sits a proof page (`D`) with the diagram, the numbers and an explanation long enough to be read alone.

**What changed from the three acts, and why**
- The chest is the real scan, ray-marched live with baked shadows. No procedural anatomy is left, so nothing needs the `illustration` label.
- A picture must explain its sentence. Decorative objects (glowing nodule in a wire box, glass cube, cache ring) were replaced by the real thing they stood for: laser sheets at the nodule's real coordinates, the real box cut out of the real lung, a race that replays the measured read times.
- The unrecorded `subset0` noise pilot is gone. The noise result now cites only recorded runs.
- Ring (amber) = ground truth. Corner brackets (cyan) = model. Solid = found, dashed or dark = missed.

**Staging that must stay honest**
- The landscape is one axial slice; height is Hounsfield units after light smoothing.
- In the sea, column height is the judge's score in log odds, and the water line is a score threshold on the same scale. Columns sit at the suspects' real left-right and front-back positions, moved apart just enough not to overlap.
- The race runs at the measured average time per box. It is not sped up.
- The archive has one box per scan. Subsets 6-8 were never downloaded and stay dark.
- The amber tissue in close-ups is the voxels inside the annotated ball, drawn at their own density and coloured by us.

**Where every number comes from**: `story/assets.json` lists the only files the deck may read. A missing file stops the build; there are no default values. `npm run test:story` compares the headline numbers with those files.

**Cache benchmark, repeated**: the older slide quoted `0.29 ms` and `~1,001x`, measured on a float32 cache format that training no longer uses. On the int16 format in use the numbers are `340.6 ms` uncached, `1.94 ms` saved, `176x`, with files `2.3x` smaller (`143` vs `329` KiB per box).

---

## Open Decisions *(Not Yet Decided)*
- **Presentation time slot**: Total live presentation duration and per-act pacing budget.
- **LinkedIn cut length**: Target duration and aspect/caption format for the short social video cut.
