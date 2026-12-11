#!/usr/bin/env python3
"""Export deterministic real LUNA16 protagonist assets for Act I presentation.

Selects the pre-registered validation-split protagonist nodule from
``candidates_V2.csv`` and ``annotations.csv``, selectively stages only that
scan's ``.mhd``/``.raw`` files from ``subset*.zip`` (or reuses them if already
extracted on disk), and writes compact 8-bit PNGs, candidate JSON, reference
float32 ``.npy`` crop, and provenance ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _extra_path in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)

from pulmonary_cad.config import get_candidates_csv_filename, get_luna_data_dir
from pulmonary_cad.data.coordinates import IrcTuple
from story_assets import (
    ATLAS_DEPTH_INDICES,
    CLIPPED_HU_WINDOW,
    DEFAULT_VAL_STRIDE,
    DEFAULT_WIDTH_IRC,
    ProtagonistSelection,
    StagedScan,
    build_haystack_payload,
    extract_scan_arrays,
    select_protagonist,
    stage_protagonist_scan,
    window_hu_to_uint8,
    write_asset_files,
)

SOURCE_SCRIPT_REL = "scripts/export_story_assets.py"
DEFAULT_OUTPUT_DIR = Path("presentation/assets/act-1")
DEFAULT_SEED = 42
DEFAULT_MAX_NEGATIVES = 3000
MAX_COMMITTED_BUDGET_BYTES = 5_000_000

__all__ = [
    "ATLAS_DEPTH_INDICES",
    "CLIPPED_HU_WINDOW",
    "DEFAULT_VAL_STRIDE",
    "DEFAULT_WIDTH_IRC",
    "ExportConfig",
    "ProtagonistSelection",
    "StagedScan",
    "build_arg_parser",
    "build_haystack_payload",
    "export_story_assets",
    "extract_scan_arrays",
    "format_export_summary",
    "main",
    "select_protagonist",
    "stage_protagonist_scan",
    "window_hu_to_uint8",
]


@dataclass(frozen=True)
class ExportConfig:
    """Configuration options for exporting Act I real-data story assets."""

    data_dir: Path
    archive_dir: Path
    output_dir: Path
    seed: int = DEFAULT_SEED
    max_negatives: int = DEFAULT_MAX_NEGATIVES
    val_stride: int = DEFAULT_VAL_STRIDE


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for exporting Act I real LUNA16 presentation assets."""
    parser = argparse.ArgumentParser(
        description="Export pre-registered protagonist LUNA16 assets for Act I.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(get_luna_data_dir()),
        help="Directory containing annotations.csv, candidates_V2.csv, and subset folders/zips.",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Optional directory holding subset*.zip archives (defaults to --data-dir).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for exported assets and manifest.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for deterministic Beat 02 negative candidate sampling.",
    )
    parser.add_argument(
        "--max-negatives",
        type=int,
        default=DEFAULT_MAX_NEGATIVES,
        help="Maximum class==0 candidates included in beat02_candidates.json.",
    )
    parser.add_argument(
        "--val-stride",
        type=int,
        default=DEFAULT_VAL_STRIDE,
        help="Patient/series-level validation stride matching _split_by_series.",
    )
    return parser


def _git_commit_sha() -> str:
    """Return the current HEAD commit SHA for this repository, or 'unknown'."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _repo_relative_path(path: Path) -> str:
    """Return a POSIX path relative to REPO_ROOT when inside the repo."""
    resolved = path.resolve()
    root_resolved = REPO_ROOT.resolve()
    if resolved.is_relative_to(root_resolved):
        return resolved.relative_to(root_resolved).as_posix()
    return (DEFAULT_OUTPUT_DIR / path.name).as_posix()


def _make_asset_entry(provenance: dict, file_path: Path, meta: dict) -> dict:
    """Assemble one standardized asset record for ``manifest.json``."""
    return {
        "asset_id": meta["asset_id"],
        "file": file_path.name,
        "path": _repo_relative_path(file_path),
        "act": 1,
        "beat": meta["beat"],
        "kind": "real",
        "series_uid": provenance["series_uid"],
        "source_script": SOURCE_SCRIPT_REL,
        "git_commit": provenance["git_commit"],
        "seed": meta["seed"],
        "date": provenance["export_date"],
        "data_files": list(provenance["data_files_list"]),
        "hu_window": meta["hu_window"],
        "size_bytes": file_path.stat().st_size,
        "loaded_by_deck": meta["loaded_by_deck"],
        "notes": meta["notes"],
    }


def _build_asset_entries(
    paths: dict[str, Path],
    extraction: dict,
    provenance: dict,
    seed: int,
) -> list[dict]:
    """Create the 5 per-asset manifest entries after files are written to disk."""
    rows, cols = extraction["clipped_slice"].shape
    slice_idx = extraction["center_irc"].index
    raw_lo, raw_hi = extraction["true_hu_range"]
    clip_win = [CLIPPED_HU_WINDOW[0], CLIPPED_HU_WINDOW[1]]
    specs = [
        ("raw", "beat04-hu-raw", "04", None, [raw_lo, raw_hi], True,
         f"Unclipped {rows}x{cols} axial CT slice at index {slice_idx} linearly mapped from true [min_hu, max_hu]."),
        ("clipped", "beat04-hu-clipped", "04", None, clip_win, True,
         f"Pipeline Ct.hu_a {rows}x{cols} axial slice at index {slice_idx} clipped to [-1000, +1000] HU."),
        ("atlas", "beat06-crop-atlas", "06", None, clip_win, True,
         "8-slice horizontal atlas (384x48) at depth indices 2, 6, 10, 14, 18, 22, 26, 30 from getCtRawCandidate."),
        ("npy", "beat06-crop-npy", "06", None, clip_win, False,
         "Reference float32 (1, 32, 48, 48) candidate crop from getCtRawCandidate (not loaded by deck)."),
        ("haystack", "beat02-candidates", "02", seed, None, True,
         "Real candidates_V2.csv patient coordinates [x, y, z, class] for protagonist scan (no series_uid)."),
    ]
    return [
        _make_asset_entry(
            provenance,
            paths[key],
            {
                "asset_id": asset_id,
                "beat": beat,
                "seed": entry_seed,
                "hu_window": hu_win,
                "loaded_by_deck": loaded,
                "notes": notes,
            },
        )
        for key, asset_id, beat, entry_seed, hu_win, loaded, notes in specs
    ]


def _build_protagonist_section(
    selection: ProtagonistSelection,
    staged: StagedScan,
    extraction: dict,
    haystack_payload: dict,
) -> dict:
    """Build the ``protagonist`` object stored inside ``manifest.json``."""
    full_counts = haystack_payload["full_scan_counts"]
    exported_counts = haystack_payload["exported_counts"]
    center_irc: IrcTuple = extraction["center_irc"]
    return {
        "series_uid": selection.series_uid,
        "subset": staged.subset_name,
        "subset_archive": staged.subset_archive,
        "diameter_mm": selection.diameter_mm,
        "abs_diff_from_median_mm": abs(
            selection.diameter_mm - selection.target_median_diameter_mm
        ),
        "annotation_xyz_mm": list(selection.annotation_xyz),
        "matched_candidate_xyz_mm": list(selection.matched_candidate_xyz),
        "matched_positive_candidates_count": selection.matched_positive_count,
        "center_irc": [int(center_irc.index), int(center_irc.row), int(center_irc.col)],
        "ct_shape_irc": extraction["ct_shape_irc"],
        "slice_shape_rc": [int(d) for d in extraction["clipped_slice"].shape],
        "voxel_spacing_xyz_mm": extraction["voxel_spacing_xyz"],
        "origin_xyz_mm": extraction["origin_xyz"],
        "true_hu_range": list(extraction["true_hu_range"]),
        "clipped_hu_range": [CLIPPED_HU_WINDOW[0], CLIPPED_HU_WINDOW[1]],
        "candidate_counts": {
            "total": full_counts["total"],
            "positives": full_counts["positives"],
            "negatives": full_counts["negatives"],
            "exported_negatives": exported_counts["negatives"],
        },
    }


def _assemble_manifest(
    config: ExportConfig,
    selection: ProtagonistSelection,
    staged: StagedScan,
    bundle: dict,
) -> dict:
    """Assemble the complete provenance ``manifest.json`` dictionary."""
    provenance = bundle["provenance"]
    assets = bundle["assets"]
    return {
        "schema_version": 1,
        "act": 1,
        "source_script": SOURCE_SCRIPT_REL,
        "git_commit": provenance["git_commit"],
        "date": provenance["export_date"],
        "timestamp_utc": provenance["timestamp_utc"],
        "seed": config.seed,
        "data_files": {
            "annotations_csv": "annotations.csv",
            "candidates_csv": provenance["candidates_csv"],
            "subset_archive": staged.subset_archive,
            "mhd_file": staged.mhd_path.name,
            "raw_file": staged.raw_path.name,
        },
        "selection_rule": {
            "validation_split": "sorted(distinct series_uids in candidates_V2.csv)[::val_stride]",
            "val_stride": config.val_stride,
            "total_distinct_series": selection.total_series_count,
            "validation_series_count": selection.val_series_count,
            "total_annotations_count": selection.total_annotations_count,
            "target_median_diameter_mm": selection.target_median_diameter_mm,
            "matching_rule": "class == 1 in candidates CSV with |cand[i] - ann[i]| <= diameter_mm / 4 per axis",
            "tie_breakers": [
                "lowest series_uid",
                "lowest annotation (coordX, coordY, coordZ)",
                "closest matched class==1 candidate to annotation center",
            ],
        },
        "protagonist": _build_protagonist_section(
            selection,
            staged,
            bundle["extraction"],
            bundle["haystack_payload"],
        ),
        "act2_failure_case": None,
        "atlas_layout": {
            "columns": len(ATLAS_DEPTH_INDICES),
            "rows": 1,
            "tile_width": DEFAULT_WIDTH_IRC[2],
            "tile_height": DEFAULT_WIDTH_IRC[1],
            "depth_indices": list(ATLAS_DEPTH_INDICES),
        },
        "total_assets_bytes": sum(int(entry["size_bytes"]) for entry in assets),
        "assets": assets,
    }


def export_story_assets(config: ExportConfig) -> dict:
    """Run the full deterministic Act I real-data asset export and return manifest dict."""
    candidates_csv = get_candidates_csv_filename()
    selection, scan_candidates = select_protagonist(
        config.data_dir,
        candidates_filename=candidates_csv,
        val_stride=config.val_stride,
    )

    with (
        tempfile.TemporaryDirectory(prefix="story_assets_scan_") as scan_tmp,
        tempfile.TemporaryDirectory(prefix="story_assets_cache_") as cache_tmp,
    ):
        staged = stage_protagonist_scan(
            selection.series_uid,
            data_dir=config.data_dir,
            archive_dir=config.archive_dir,
            temp_root=Path(scan_tmp),
        )
        extraction = extract_scan_arrays(selection, staged, Path(cache_tmp))

    haystack_payload = build_haystack_payload(
        scan_candidates,
        protagonist_xyz=selection.matched_candidate_xyz,
        seed=config.seed,
        max_negatives=config.max_negatives,
    )

    now_utc = datetime.now(timezone.utc)
    provenance = {
        "git_commit": _git_commit_sha(),
        "export_date": now_utc.strftime("%Y-%m-%d"),
        "timestamp_utc": now_utc.isoformat(),
        "candidates_csv": candidates_csv,
        "data_files_list": (
            "annotations.csv",
            candidates_csv,
            staged.subset_archive,
            staged.mhd_path.name,
            staged.raw_path.name,
        ),
        "series_uid": selection.series_uid,
    }
    paths = write_asset_files(config.output_dir, extraction, haystack_payload)
    assets = _build_asset_entries(paths, extraction, provenance, config.seed)
    manifest = _assemble_manifest(
        config,
        selection,
        staged,
        {
            "extraction": extraction,
            "haystack_payload": haystack_payload,
            "provenance": provenance,
            "assets": assets,
        },
    )

    manifest_path = config.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    total_dir_bytes = manifest["total_assets_bytes"] + manifest_path.stat().st_size
    if total_dir_bytes >= MAX_COMMITTED_BUDGET_BYTES:
        raise RuntimeError(
            f"Exported Act I assets exceed 5 MB budget: {total_dir_bytes:,} bytes."
        )
    return manifest


def format_export_summary(manifest: dict, output_dir: Path) -> str:
    """Format a compact summary table of exported files and protagonist metadata."""
    protag = manifest["protagonist"]
    counts = protag["candidate_counts"]
    lines = [
        "Act I Real-Data Story Asset Export Summary",
        "-" * 60,
        f"Subset archive      : {protag['subset_archive']}",
        f"Diameter (mm)       : {protag['diameter_mm']:.4f} "
        f"(median target {manifest['selection_rule']['target_median_diameter_mm']:.4f})",
        f"True HU range       : [{protag['true_hu_range'][0]:.1f}, {protag['true_hu_range'][1]:.1f}]",
        f"Center IRC / shape  : {protag['center_irc']} / {protag['ct_shape_irc']}",
        f"Scan candidates     : {counts['total']:,} total "
        f"({counts['positives']} pos, {counts['negatives']:,} neg; "
        f"{counts['exported_negatives']:,} neg exported)",
        "-" * 60,
    ]
    for asset in manifest["assets"]:
        lines.append(f"  {asset['file']:<26} {asset['size_bytes']:>10,} bytes  (beat {asset['beat']})")
    manifest_bytes = (output_dir / "manifest.json").stat().st_size
    total_bytes = manifest["total_assets_bytes"] + manifest_bytes
    lines.append(f"  {'manifest.json':<26} {manifest_bytes:>10,} bytes")
    lines.append("-" * 60)
    lines.append(f"Total output size   : {total_bytes:,} bytes ({total_bytes / 1024:.1f} KiB)")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Act I story asset export."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    data_dir = args.data_dir.resolve()
    archive_dir = (args.archive_dir or args.data_dir).resolve()
    output_dir = args.output_dir.resolve()
    config = ExportConfig(
        data_dir=data_dir,
        archive_dir=archive_dir,
        output_dir=output_dir,
        seed=args.seed,
        max_negatives=args.max_negatives,
        val_stride=args.val_stride,
    )
    manifest = export_story_assets(config)
    print(format_export_summary(manifest, output_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
