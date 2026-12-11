# Pulmonary Nodule CAD — Three-Act Story & Visual Contract

## Thesis Candidate
> Almost every candidate in a CT scan is noise; we built the pipeline that turns one real scan into evidence a model can learn from, and we show what it finds and what it misses.

## Narrative Rule
- Follow **one real protagonist nodule** across Acts I, II, and III.
- Select the protagonist by a **pre-registered rule written before inspecting model predictions** (for example: validation split, median annotated diameter in `annotations.csv`).
- Pair it with **one real failure case** (false negative or false positive), also selected by an explicit rule written upfront.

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
- **Act II metric honesty**: On `candidates.csv` (V1), positive candidate prevalence is ~0.25% (`1,351 / 551,065`). Never headline raw accuracy — report sensitivity (recall), precision / PR-AUC, F1, or FROC on a **patient/series-level split** (`_split_by_series`). Always state the **V1 recall ceiling** when reporting sensitivity: per the LUNA16 data page (`luna16.grand-challenge.org/Data/`), the V1 candidate list detects `1,120 / 1,186` annotated nodules (~94.4%), capping nodule-level recall at roughly 94% for any model that only classifies candidates. List **switching to V2 candidates** (`candidates_V2.csv`, detecting `1,166 / 1,186` ≈ 98.3%) as an optional future improvement, not as done.
- **Act III ground truth**: State explicitly on screen and in notes what ground-truth mask definition is used before presenting any segmentation or end-to-end scores.

## Credits Slide Requirement
Every public deck cut must include a credits/disclaimer line or slide citing:
- **LUNA16** (CC BY 4.0)
- **LIDC-IDRI** (CC BY 3.0)
- **Stevens, Antiga & Viehmann**, *Deep Learning with PyTorch* (Manning), where pipeline patterns or cited benchmarks originate
- Disclaimer: **"Research prototype, not a diagnostic tool."**

---

## Beat Tables

### Act I — The Data Refinery (`act-1-data-refinery/`)

| ID | One-Sentence Message | Evidence Source | Status |
| --- | --- | --- | --- |
| 01 | Raw LUNA16 MetaIO scans (888 scans, 10 subsets) enter the refinery to become `(1, 32, 48, 48)` tensors. | LUNA16 data spec; `src/pulmonary_cad/data/ct.py`; `notebooks/01_data_exploration.ipynb` (subset0 = 89 scans) | Verified |
| 02 | Almost every voxel and candidate is noise — only a tiny fraction are positive candidates, and multiple can hit one nodule. | LUNA16 V1 `candidates.csv` (551,065 / 1,351; 1,120/1,186 ≈ 94.4% recall ceiling per LUNA16 data page); Stevens et al. Ch. 10 (99.9999%) | Verified (LUNA16 V1 spec; Drive CSV sanity-check optional) |
| 03 | Candidate coordinates and radiologist diameters live in two CSVs and are stitched by a per-axis `Δ ≤ diameter/4` box check. | `src/pulmonary_cad/data/datasets.py` (`_load_candidate_info_list`, `lru_cache(maxsize=2)`); LUNA16 `candidates.csv` (V1) & `annotations.csv` (1,186) | Verified (LUNA16 V1 spec; Drive CSV sanity-check optional) |
| 04 | Clipping CT intensities to `[-1000, +1000]` HU removes out-of-FOV markers and bone/metal glare while preserving soft tissue. | `src/pulmonary_cad/data/ct.py:34` (`ct_a.clip(-1000, 1000, ct_a)`); procedural slice labeled illustration | Verified (procedural illustration) |
| 05 | Patient millimeter coordinates (`_xyz`, LPS) map to anisotropic voxel indices (`_irc`) via origin, spacing, and direction cosines. | `src/pulmonary_cad/data/coordinates.py` (`xyz2irc`, `irc2xyz`); `tests/test_coordinates.py` | Verified |
| 06 | `LunaDataset` crops a clamped `(1, 32, 48, 48)` float32 patch around each candidate and returns `(candidate_t, pos_t, series_uid, center_irc)`. | `src/pulmonary_cad/data/datasets.py:280-308`; `notebooks/02_train_classifier.ipynb:482` | Verified |
| 07 | Two-tier caching (`_get_ct_cached` `lru_cache(maxsize=1, typed=True)` + gzip `FanoutCache`) pays the full-CT read cost once so training reads 73,728-value (`~2¹⁶`) crops instead of `~2²⁵`-value volumes. | `src/pulmonary_cad/data/cache.py`; `datasets.py`; `prepcache.py`; ~50× speedup cited to Stevens et al. Ch. 10 (gzip caveat noted; `scripts/benchmark_cache.py`) | Verified (speedup cited; Colab benchmark ready) |
| 08 | Validation holds out every 10th CT scan (`sorted(series_uids)[::10]`, equal-size scan cubes) so no patient/scan leaks across train and validation. | `src/pulmonary_cad/data/datasets.py:164-177` on `main` (`_split_by_series`); `tests/test_checkpoints_and_tb.py:377` | Verified against `main` |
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
