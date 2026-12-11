# Presentation Real-Image Assets

Real LUNA16 CT slices, crops, segmentation overlays, and diagnostic plots exported from notebooks live in this directory (once exported). **No assets are exported yet.**

## Planned Asset Manifest (`manifest.json`)

Every real image exported for Acts I–III must have an entry in `presentation/assets/manifest.json` before it is referenced by any beat:

```json
{
  "schema_version": 1,
  "assets": [
    {
      "asset_id": "protagonist-axial-hu-clamped",
      "path": "presentation/assets/act-1/protagonist-axial-hu-clamped.png",
      "act": 1,
      "beat": "04",
      "kind": "real",
      "series_uid": "<LUNA16 series_uid>",
      "notebook": "notebooks/01_data_exploration.ipynb",
      "cell": "<cell id or index>",
      "seed": 42,
      "date": "YYYY-MM-DD",
      "git_commit": "<40-char SHA>",
      "notes": "Clamped [-1000, +1000] HU axial slice of the pre-registered protagonist nodule."
    }
  ]
}
```

## Required Fields
- `asset_id`: Unique kebab-case identifier.
- `path`: Repo-relative path to the exported PNG/WebP file.
- `act` / `beat`: Target presentation act (`1`–`3`) and 2-digit beat ID.
- `kind`: `"real"` (derived directly from LUNA16 data/model outputs) or `"illustration"` (must also be labeled `"illustration"` on screen).
- `series_uid`: LUNA16 DICOM series UID when the asset depicts a scan or candidate.
- `notebook` & `cell`: Exact notebook path and cell ID that generated the file.
- `seed`: Random seed (or `null` if deterministic) used during generation.
- `date`: ISO-8601 export date (`YYYY-MM-DD`).
- `git_commit`: Exact git commit SHA at export time (clean working tree for code under `src/`).

## Rules
- Never edit exported evidence images manually (no hand-drawn annotations, recoloring, or cropping outside the generating notebook cell).
- Do not commit raw `.mhd`/`.raw` CT volumes or large intermediate caches here — only presentation-sized exported images.
