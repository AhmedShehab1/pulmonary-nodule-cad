# Presentation Real-Image Assets

Real LUNA16 CT slices, crops, candidate point clouds, segmentation overlays, and diagnostic plots exported by deterministic scripts or notebooks live under act-specific subdirectories (for example `presentation/assets/act-1/`). Total committed asset size per act must stay well under **5 MB**.

## Act I Export (`presentation/assets/act-1/`)

Generated deterministically by `scripts/export_story_assets.py` from LUNA16 (`annotations.csv`, `candidates_V2.csv`, and selective zip extraction of the single pre-registered protagonist scan from `subset*.zip`):

| File | Beat | Loaded by Deck | Description |
| --- | --- | --- | --- |
| `beat04_hu_raw.png` | 04 | Yes | Native `512×512` 8-bit grayscale lossless PNG of the protagonist axial slice linearly windowed to the scan's true unclipped `[min_hu, max_hu]` range. |
| `beat04_hu_clipped.png` | 04 | Yes | Native `512×512` 8-bit grayscale lossless PNG of the same slice from `Ct.hu_a` clipped to `[-1000, +1000]` HU. |
| `beat06_crop_atlas.png` | 06 | Yes | `384×48` 8-bit grayscale lossless PNG horizontal strip (`8 × 48×48` tiles) from depth indices `2, 6, 10, 14, 18, 22, 26, 30` of the `(1, 32, 48, 48)` patch windowed to `[-1000, +1000]` HU. |
| `beat06_crop.npy` | 06 | No (reference only) | Exact `(1, 32, 48, 48)` float32 patch from `getCtRawCandidate` saved for offline quantitative verification. |
| `beat02_candidates.json` | 02 | Yes | Real `candidates_V2.csv` coordinates `[x, y, z, class]` (patient LPS mm) of the protagonist scan — all `class == 1` positives and at most `3,000` deterministically sampled negatives, plus full-scan counts. Contains **no** `series_uid`. |
| `manifest.json` | All | Metadata only (sanitized in bundle) | Complete provenance manifest recording protagonist selection, true HU range, archive name, byte sizes, and `"act2_failure_case": null` placeholder. |

## Asset Manifest Schema (`presentation/assets/act-1/manifest.json`)

Every exported real asset must have an entry in the act's `manifest.json` before it is referenced by any beat:

```json
{
  "schema_version": 1,
  "act": 1,
  "source_script": "scripts/export_story_assets.py",
  "git_commit": "<40-char SHA>",
  "date": "YYYY-MM-DD",
  "timestamp_utc": "YYYY-MM-DDTHH:MM:SS+00:00",
  "seed": 42,
  "data_files": {
    "annotations_csv": "annotations.csv",
    "candidates_csv": "candidates_V2.csv",
    "subset_archive": "subsetN.zip",
    "mhd_file": "<series_uid>.mhd",
    "raw_file": "<series_uid>.raw"
  },
  "protagonist": {
    "series_uid": "<LUNA16 series_uid>",
    "subset": "subsetN",
    "subset_archive": "subsetN.zip",
    "diameter_mm": 6.43,
    "annotation_xyz_mm": [0.0, 0.0, 0.0],
    "matched_candidate_xyz_mm": [0.0, 0.0, 0.0],
    "center_irc": [0, 0, 0],
    "true_hu_range": [-3024.0, 3071.0],
    "clipped_hu_range": [-1000.0, 1000.0],
    "candidate_counts": { "total": 0, "positives": 0, "negatives": 0, "exported_negatives": 0 }
  },
  "act2_failure_case": null,
  "assets": [
    {
      "asset_id": "beat04-hu-clipped",
      "file": "beat04_hu_clipped.png",
      "path": "presentation/assets/act-1/beat04_hu_clipped.png",
      "act": 1,
      "beat": "04",
      "kind": "real",
      "series_uid": "<LUNA16 series_uid>",
      "source_script": "scripts/export_story_assets.py",
      "git_commit": "<40-char SHA>",
      "seed": null,
      "date": "YYYY-MM-DD",
      "data_files": ["annotations.csv", "candidates_V2.csv", "subsetN.zip", "<series_uid>.mhd", "<series_uid>.raw"],
      "hu_window": [-1000.0, 1000.0],
      "size_bytes": 102400,
      "loaded_by_deck": true,
      "notes": "Clipped [-1000, +1000] HU axial slice of the pre-registered protagonist nodule."
    }
  ]
}
```

## Act II Run Records (`presentation/assets/act-2/runs/`)

Recorded JSON summaries and evaluation reports for Act II classifier runs (`run_summary.json`, `eval_val.json`, `eval_test.json`, and `index.json`) are collected exclusively by `scripts/collect_run_summaries.py`. See `presentation/assets/act-2/runs/README.md` for schema and de-identification rules. Checkpoints (`.pt`) and TensorBoard event files stay on Drive/local `runs/` and are never copied here.

## Act II Training Curves (`presentation/assets/act-2/curves/`)

Compact per-epoch train/validation TensorBoard scalar curves (`loss/all`, `correct/pos`, `correct/neg`, `pr/recall`, `pr/precision`) exported from Drive TensorBoard event files by `scripts/export_tb_curves.py` into `<runs_root>/_deck_export/curves/` (`index.json` + one `<run_name>.json` per run) and copied here for the Act II deck.

## Act II Real-Image Crops (`presentation/assets/act-2/crops/`)

Generated deterministically from locked `eval_test.json`, `presentation/assets/act-1/manifest.json`, and selective zip extraction of only the two target scans from `subset9.zip` by `scripts/export_act2_assets.py`:

| File | Beat | Loaded by Deck | Description |
| --- | --- | --- | --- |
| `beat07_protagonist_crop_atlas.png` | 07 | Yes | `384×48` 8-bit grayscale lossless PNG horizontal strip (`8 × 48×48` tiles) of the Act I protagonist nodule windowed to `[-1000, +1000]` HU. |
| `beat07_protagonist_crop_center.png` | 07 | Yes | `48×48` 8-bit grayscale lossless PNG of the protagonist center axial slice (`depth=16`) windowed to `[-1000, +1000]` HU. |
| `beat07_protagonist_crop.npy` | 07 | No (reference only) | Exact `(1, 32, 48, 48)` float32 patch from `getCtRawCandidate`. |
| `beat08_failure_crop_atlas.png` | 08 | Yes | `384×48` 8-bit grayscale lossless PNG horizontal strip of the pre-registered failure-case nodule (`subset9` scan ordinal `84`) windowed to `[-1000, +1000]` HU. |
| `beat08_failure_crop_center.png` | 08 | Yes | `48×48` 8-bit grayscale lossless PNG of the failure-case center axial slice (`depth=16`) windowed to `[-1000, +1000]` HU. |
| `beat08_failure_crop.npy` | 08 | No (reference only) | Exact `(1, 32, 48, 48)` float32 patch from `getCtRawCandidate`. |
| `act2_crops.json` | 07–08 | Yes | De-identified scores, threshold, verdicts, diameters, and voxel geometry for both crops. Contains **no** `series_uid`. |
| `manifest.json` | All | Metadata only (sanitized in bundle) | Complete provenance manifest following the Act I schema (`series_uid` kept strictly in `manifest.json`). |

## Rules
- Never edit exported evidence images manually (no hand-drawn annotations, recoloring, or cropping outside the generating script/notebook).
- Keep `series_uid` strictly in `manifest.json` — never render `series_uid` on screen or embed it into `beat02_candidates.json` or the offline single-file HTML bundle.
- Do not commit raw `.mhd`/`.raw`/`.zraw` CT volumes, `subset*.zip` archives, or temporary staging caches — only presentation-sized exported assets and `manifest.json`.

## Story Deck Export (`presentation/assets/story/`)

Real data only, about 4 MB. Every JSON file records its creation time and git commit. No file contains a `series_uid`: scans are numbered by their position in the sorted split.

| File | Made by | Description |
| --- | --- | --- |
| `scan.json` | `export_story_volume.py` | Every number shown about the protagonist scan: size, HU histogram, voxel spacing, origin, nodule position. |
| `volume_hu.webp`, `volume_lung.webp` | `export_story_volume.py` | The scan at `1.45 mm`, `205 × 248 × 248`, HU `[-1000, 600]`, and a display-only lung mask (LUNA16 `seg-lungs`, pulled in by about 3 mm, minus one loop of bowel that LUNA16 labels as lung in this scan). |
| `slices.webp`, `crop.webp` | `export_story_volume.py` | Every second axial slice at `400 × 400`, and the 32 slices of the classifier's box, HU `[-1000, 400]`. |
| `nodules_val.*`, `nodules_test.*` | `export_story_nodules.py` | One `48 × 48` CT tile per annotated nodule. Validation also stores which Act II runs found it; the export fails unless the flags add up to the recorded counts. |
| `activations.json`, `classifier_maps.webp`, `unet_*.webp` | `export_story_activations.py` | Real feature maps of the locked classifier and the chosen U-Net on the protagonist nodule. |
| `film/light.webp`, `film/detail_*.webp`, `film/land.png`, `film/film.json` | `export_story_film.py` | Baked shadow and ambient light for the 3D view, a `0.72 mm` block around the nodule, the nodule's slice with 16-bit Hounsfield values, and the 20 slices on the opening film sheet. |
| `film/archive.*` | `export_story_archive.py` | One `48 × 48` slice per scan and the part it plays: train, validation, test or unused. |
| `film/classifier_volumes.png`, `film/unet_decks.webp` | `export_story_activations.py` | Every activation of the classifier, and eight channels per U-Net level, on the protagonist nodule. |
| `joined_val.json`, `joined_test.json` | `evaluate_joined_system.py` | Recorded results of the joined system. |
| `scouts/*_val.json` | `evaluate_joined_system.py` | The same validation report for each of the six U-Net options that competed: the December run, seeds 0 and 1, their `mean` and `max`, and all three. |
| `unet_run_summary.json` | `train_segmentation.py` | Settings and per-epoch scores of the chosen U-Net. |
