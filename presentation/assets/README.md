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

## Rules
- Never edit exported evidence images manually (no hand-drawn annotations, recoloring, or cropping outside the generating script/notebook).
- Keep `series_uid` strictly in `manifest.json` — never render `series_uid` on screen or embed it into `beat02_candidates.json` or the offline single-file HTML bundle.
- Do not commit raw `.mhd`/`.raw`/`.zraw` CT volumes, `subset*.zip` archives, or temporary staging caches — only presentation-sized exported assets and `manifest.json`.
