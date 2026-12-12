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

### Act II — Nodule Classification *(Owner: TBD)*

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| | | | |

### Act III — Full-CT Segmentation *(Owner: TBD)*

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| | | | |

---

## Open Decisions *(Not Yet Decided)*
- **Act III ground truth**: LIDC-IDRI radiologist contours vs lung-only / spherical proxy masks vs another target.
- **Presentation time slot**: Total live presentation duration and per-act pacing budget.
- **LinkedIn cut length**: Target duration and aspect/caption format for the short social video cut.
