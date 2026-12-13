#!/usr/bin/env python3
"""Export real subset9 protagonist and failure-case crops for Act II scenes.

Reads the locked held-out ``eval_test.json`` and Act I ``manifest.json``,
resolves the failure-case scan ordinal against ``subset9`` without full archive
extraction, selectively stages only those two scans from ``subset9.zip`` (or
reuses them if already extracted), and writes 8-bit lossless PNG atlases/center
slices, reference float32 ``.npy`` crops, a de-identified deck JSON
(``act2_crops.json``), and provenance ``manifest.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for _extra_path in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _extra_path not in sys.path:
        sys.path.insert(0, _extra_path)

from pulmonary_cad.config import get_candidates_csv_filename, get_luna_data_dir
from pulmonary_cad.data.coordinates import IrcTuple
from pulmonary_cad.utils.provenance import write_json_atomic
from story_assets import (
    ATLAS_DEPTH_INDICES,
    CLIPPED_HU_WINDOW,
    DEFAULT_WIDTH_IRC,
    ScanStagingPaths,
    StagedScan,
    extract_nodule_crop,
    list_subset_series_uids,
    stage_subset_scan,
    write_crop_files,
)

SOURCE_SCRIPT_REL = "scripts/export_act2_assets.py"
TARGET_SUBSET = "subset9"
DEFAULT_EVAL_TEST = Path(
    "presentation/assets/act-2/runs/"
    "2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1/eval_test.json"
)
DEFAULT_ACT1_MANIFEST = Path("presentation/assets/act-1/manifest.json")
DEFAULT_OUTPUT_DIR = Path("presentation/assets/act-2/crops")
MAX_COMMITTED_BUDGET_BYTES = 5_000_000
DICOM_UID_PATTERN = re.compile(r"1\.3\.6\.1\.4\.1\.\d+")
COORD_MATCH_TOL_MM = 1e-3


@dataclass(frozen=True)
class Act2ExportConfig:
    """Configuration for exporting Act II subset9 protagonist and failure-case crops."""

    data_dir: Path
    archive_dir: Path
    output_dir: Path
    eval_test_path: Path
    act1_manifest_path: Path


@dataclass(frozen=True)
class NoduleTarget:
    """Resolved scan UID, coordinates, and locked classifier score for one nodule."""

    key: str
    beat: str
    prefix: str
    series_uid: str
    center_xyz_mm: tuple[float, float, float]
    diameter_mm: float | None
    score: float
    found: bool
    threshold: float
    extra_meta: dict[str, Any]


@dataclass(frozen=True)
class ExportedCrop:
    """Extraction geometry, staging provenance, and written files for one nodule."""

    target: NoduleTarget
    staged: StagedScan
    extraction: dict[str, Any]
    paths: dict[str, Path]


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI parser for exporting Act II real LUNA16 subset9 crops."""
    parser = argparse.ArgumentParser(
        description=(
            "Selectively extract subset9 protagonist and failure-case crops with "
            "their locked test scores for Act II presentation scenes."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(get_luna_data_dir()),
        help="Directory containing LUNA16 CSVs and optional extracted subset9 folder.",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Directory containing subset9.zip (and CSVs if absent from --data-dir).",
    )
    parser.add_argument(
        "--eval-test",
        type=Path,
        default=DEFAULT_EVAL_TEST,
        help="Locked held-out eval_test.json from the winning Act II checkpoint.",
    )
    parser.add_argument(
        "--act1-manifest",
        type=Path,
        default=DEFAULT_ACT1_MANIFEST,
        help="Act I manifest.json identifying the protagonist scan and candidate center.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for Act II PNGs, .npy crops, act2_crops.json, and manifest.json.",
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


def _find_csv(filename: str, data_dir: Path, archive_dir: Path) -> Path | None:
    """Locate a LUNA16 CSV file in ``data_dir`` first, falling back to ``archive_dir``."""
    for base in (data_dir, archive_dir):
        candidate = base / filename
        if candidate.is_file():
            return candidate
    return None


def _read_candidate_uids(candidates_csv_path: Path) -> set[str]:
    """Return all distinct ``seriesuid`` values present in ``candidates_V2.csv``."""
    with open(candidates_csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return {row[0] for row in reader if row}


def _annotation_matches_target(
    row: Sequence[str],
    series_uid: str,
    center_xyz: tuple[float, float, float],
    diameter_mm: float | None,
) -> bool:
    """Return True when one ``annotations.csv`` row matches UID, coordinates, and diameter."""
    if not row or row[0] != series_uid:
        return False
    coords = (float(row[1]), float(row[2]), float(row[3]))
    if not all(abs(coords[i] - center_xyz[i]) <= COORD_MATCH_TOL_MM for i in range(3)):
        return False
    if diameter_mm is None:
        return True
    return abs(float(row[4]) - diameter_mm) <= COORD_MATCH_TOL_MM


def _verify_failure_annotation(
    annotations_path: Path,
    series_uid: str,
    center_xyz: tuple[float, float, float],
    diameter_mm: float | None,
) -> None:
    """Cross-check that ``series_uid`` contains the failure-case annotation in CSV."""
    with open(annotations_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if _annotation_matches_target(row, series_uid, center_xyz, diameter_mm):
                return
    raise ValueError(
        f"Resolved scan ordinal UID does not match failure_case coordinates "
        f"{center_xyz} (diameter={diameter_mm}) in {annotations_path}."
    )


def _validate_eval_test_fields(report: dict[str, Any], eval_test_path: Path) -> None:
    """Verify required top-level fields on a locked final-test evaluation report."""
    if report.get("split") != "test":
        raise ValueError(f"Expected split='test' in {eval_test_path}")
    if not report.get("final_test"):
        raise ValueError(f"Expected final_test=true in {eval_test_path}")


def _load_eval_test(eval_test_path: Path) -> dict[str, Any]:
    """Read and validate the locked ``eval_test.json`` report."""
    report = json.loads(eval_test_path.read_text(encoding="utf-8"))
    _validate_eval_test_fields(report, eval_test_path)
    protagonist = report.get("protagonist")
    if not isinstance(protagonist, dict) or not protagonist.get("act1_nodule"):
        raise ValueError(f"Missing protagonist.act1_nodule in {eval_test_path}")
    if not report.get("failure_case"):
        raise ValueError(f"Missing failure_case in {eval_test_path}")
    return report


def _resolve_protagonist_target(
    act1_manifest_path: Path,
    eval_test: dict[str, Any],
) -> NoduleTarget:
    """Build the Beat 07 protagonist crop target from Act I manifest and eval_test."""
    manifest = json.loads(act1_manifest_path.read_text(encoding="utf-8"))
    protag = manifest["protagonist"]
    if protag.get("subset") != TARGET_SUBSET:
        raise ValueError(
            f"Expected protagonist in {TARGET_SUBSET}, found {protag.get('subset')!r}"
        )
    act1_verdict = eval_test["protagonist"]["act1_nodule"]
    coords = protag["matched_candidate_xyz_mm"]
    threshold = float(eval_test["chosen_threshold"]["value"])
    return NoduleTarget(
        key="protagonist",
        beat="07",
        prefix="beat07_protagonist",
        series_uid=str(protag["series_uid"]),
        center_xyz_mm=(float(coords[0]), float(coords[1]), float(coords[2])),
        diameter_mm=float(act1_verdict["diameter_mm"]),
        score=float(act1_verdict["max_score"]),
        found=bool(act1_verdict["found"]),
        threshold=threshold,
        extra_meta={
            "annotation_xyz_mm": [float(v) for v in protag["annotation_xyz_mm"]],
            "candidates_total": int(eval_test["protagonist"]["candidates_total"]),
            "positives": int(eval_test["protagonist"]["positives"]),
            "false_positives_at_threshold": int(
                eval_test["protagonist"]["false_positives_at_threshold"]
            ),
        },
    )


def resolve_subset9_scan_uids(
    data_dir: Path,
    archive_dir: Path,
    candidates_filename: str | None = None,
) -> list[str]:
    """Return sorted ``subset9`` scan UIDs matching ``evaluate_classifier.py`` ordering."""
    subset_uids = list_subset_series_uids(TARGET_SUBSET, data_dir, archive_dir)
    csv_name = candidates_filename or get_candidates_csv_filename()
    cand_csv = _find_csv(csv_name, data_dir, archive_dir)
    if cand_csv is None:
        return subset_uids
    cand_uids = _read_candidate_uids(cand_csv)
    return sorted(uid for uid in subset_uids if uid in cand_uids)


def _select_uid_at_ordinal(
    scan_uids: Sequence[str],
    scan_ordinal: int,
    expected_scans: int | None,
) -> str:
    """Validate total scan count and return the ``series_uid`` at ``scan_ordinal``."""
    if expected_scans is not None and len(scan_uids) != expected_scans:
        raise ValueError(
            f"subset9 scan count mismatch: found {len(scan_uids)}, "
            f"eval_test recorded {expected_scans}."
        )
    if not (0 <= scan_ordinal < len(scan_uids)):
        raise IndexError(
            f"failure_case.scan_ordinal {scan_ordinal} out of range for "
            f"{len(scan_uids)} subset9 scans."
        )
    return scan_uids[scan_ordinal]


def _resolve_failure_target(
    config: Act2ExportConfig,
    eval_test: dict[str, Any],
) -> NoduleTarget:
    """Resolve ``failure_case.scan_ordinal`` to its ``subset9`` UID and verify CSV match."""
    fc = eval_test["failure_case"]
    scan_ordinal = int(fc["scan_ordinal"])
    scan_uids = resolve_subset9_scan_uids(config.data_dir, config.archive_dir)
    expected_raw = (eval_test.get("data") or {}).get("scans")
    expected_scans = int(expected_raw) if expected_raw is not None else None
    series_uid = _select_uid_at_ordinal(scan_uids, scan_ordinal, expected_scans)

    coords = fc["center_xyz_mm"]
    center_xyz = (float(coords[0]), float(coords[1]), float(coords[2]))
    raw_diam = fc.get("diameter_mm")
    diameter_mm = float(raw_diam) if raw_diam is not None else None

    annotations_csv = _find_csv("annotations.csv", config.data_dir, config.archive_dir)
    if annotations_csv is not None and fc.get("kind") == "false_negative":
        _verify_failure_annotation(annotations_csv, series_uid, center_xyz, diameter_mm)

    score = float(fc.get("max_score", fc.get("score")))
    return NoduleTarget(
        key="failure_case",
        beat="08",
        prefix="beat08_failure",
        series_uid=series_uid,
        center_xyz_mm=center_xyz,
        diameter_mm=diameter_mm,
        score=score,
        found=bool(fc.get("kind") != "false_negative"),
        threshold=float(fc["threshold"]),
        extra_meta={
            "kind": str(fc["kind"]),
            "selection_rule": str(fc["selection_rule"]),
            "scan_ordinal": scan_ordinal,
            "matched_positive_candidates": fc.get("matched_positive_candidates"),
        },
    )


def _export_single_target(
    target: NoduleTarget,
    config: Act2ExportConfig,
) -> ExportedCrop:
    """Selectively stage one scan from ``subset9``, extract its crop, and write PNG/NPY."""
    with (
        tempfile.TemporaryDirectory(prefix=f"act2_{target.key}_scan_") as scan_tmp,
        tempfile.TemporaryDirectory(prefix=f"act2_{target.key}_cache_") as cache_tmp,
    ):
        staged = stage_subset_scan(
            target.series_uid,
            TARGET_SUBSET,
            ScanStagingPaths(
                data_dir=config.data_dir,
                archive_dir=config.archive_dir,
                temp_root=Path(scan_tmp),
            ),
        )
        extraction = extract_nodule_crop(
            target.series_uid,
            target.center_xyz_mm,
            staged,
            Path(cache_tmp),
        )
    paths = write_crop_files(config.output_dir, target.prefix, extraction["crop_3d"])
    return ExportedCrop(target=target, staged=staged, extraction=extraction, paths=paths)


def _assert_no_uids_in_text(serialized: str, forbidden_uids: Sequence[str]) -> None:
    """Fail if any raw LUNA16 ``series_uid`` or DICOM UID leaks into a deck payload."""
    for uid in forbidden_uids:
        if uid and uid in serialized:
            raise AssertionError("Refusing to emit deck JSON containing a raw series_uid.")
    if DICOM_UID_PATTERN.search(serialized):
        raise AssertionError("Refusing to emit deck JSON containing a DICOM UID pattern.")


def _deck_crop_entry(exported: ExportedCrop) -> dict[str, Any]:
    """Assemble one de-identified crop entry for ``act2_crops.json`` (no ``series_uid``)."""
    target = exported.target
    center_irc: IrcTuple = exported.extraction["center_irc"]
    entry: dict[str, Any] = {
        "beat": target.beat,
        "diameter_mm": target.diameter_mm,
        "score": target.score,
        "found": target.found,
        "threshold": target.threshold,
        "center_irc": [int(center_irc.index), int(center_irc.row), int(center_irc.col)],
        "ct_shape_irc": exported.extraction["ct_shape_irc"],
        "voxel_spacing_xyz_mm": exported.extraction["voxel_spacing_xyz"],
        "atlas_file": exported.paths["atlas"].name,
        "center_file": exported.paths["center"].name,
    }
    if target.key == "failure_case":
        entry.update(
            {
                "kind": target.extra_meta["kind"],
                "selection_rule": target.extra_meta["selection_rule"],
                "scan_ordinal": target.extra_meta["scan_ordinal"],
                "matched_positive_candidates": target.extra_meta["matched_positive_candidates"],
            }
        )
    return entry


def _atlas_layout_dict() -> dict[str, Any]:
    """Return standard Act I/II 8-slice horizontal atlas layout metadata."""
    return {
        "columns": len(ATLAS_DEPTH_INDICES),
        "rows": 1,
        "tile_width": DEFAULT_WIDTH_IRC[2],
        "tile_height": DEFAULT_WIDTH_IRC[1],
        "depth_indices": list(ATLAS_DEPTH_INDICES),
        "center_depth_index": DEFAULT_WIDTH_IRC[0] // 2,
    }


def _build_deck_crops_payload(
    eval_test: dict[str, Any],
    protag_crop: ExportedCrop,
    failure_crop: ExportedCrop,
) -> dict[str, Any]:
    """Build the de-identified ``act2_crops.json`` payload loaded by the Act II deck."""
    return {
        "schema_version": 1,
        "act": 2,
        "kind": "act2_nodule_crops",
        "source_script": SOURCE_SCRIPT_REL,
        "run_name": eval_test["checkpoint"]["run_name"],
        "checkpoint_epoch": int(eval_test["checkpoint"]["epoch"]),
        "threshold": float(eval_test["chosen_threshold"]["value"]),
        "threshold_source": str(eval_test["chosen_threshold"]["source"]),
        "hu_window": [CLIPPED_HU_WINDOW[0], CLIPPED_HU_WINDOW[1]],
        "atlas_layout": _atlas_layout_dict(),
        "protagonist": _deck_crop_entry(protag_crop),
        "failure_case": _deck_crop_entry(failure_crop),
    }


def _make_manifest_asset(
    file_path: Path,
    provenance: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Assemble one standardized asset record matching the Act I manifest schema."""
    return {
        "asset_id": meta["asset_id"],
        "file": file_path.name,
        "path": _repo_relative_path(file_path),
        "act": 2,
        "beat": meta["beat"],
        "kind": "real",
        "series_uid": meta["series_uid"],
        "source_script": SOURCE_SCRIPT_REL,
        "git_commit": provenance["git_commit"],
        "seed": None,
        "date": provenance["export_date"],
        "data_files": list(meta["data_files"]),
        "hu_window": meta["hu_window"],
        "size_bytes": file_path.stat().st_size,
        "loaded_by_deck": meta["loaded_by_deck"],
        "notes": meta["notes"],
    }


def _crop_asset_entries(
    exported: ExportedCrop,
    provenance: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build the 3 manifest asset entries (atlas PNG, center PNG, .npy) for one crop."""
    target = exported.target
    clip_win = [CLIPPED_HU_WINDOW[0], CLIPPED_HU_WINDOW[1]]
    data_files = [
        provenance["eval_test_rel"],
        provenance["candidates_csv"],
        exported.staged.subset_archive,
        exported.staged.mhd_path.name,
        exported.staged.raw_path.name,
    ]
    label = "protagonist" if target.key == "protagonist" else "failure-case"
    specs = (
        (
            "atlas",
            f"beat{target.beat}-{target.key.replace('_', '-')}-atlas",
            True,
            f"8-slice horizontal atlas (384x48) of {label} nodule (score {target.score:.4f}) in [-1000, +1000] HU.",
        ),
        (
            "center",
            f"beat{target.beat}-{target.key.replace('_', '-')}-center",
            True,
            f"Center axial 48x48 slice (depth 16) of {label} nodule (score {target.score:.4f}) in [-1000, +1000] HU.",
        ),
        (
            "npy",
            f"beat{target.beat}-{target.key.replace('_', '-')}-npy",
            False,
            f"Reference float32 (1, 32, 48, 48) {label} crop from getCtRawCandidate (not loaded by deck).",
        ),
    )
    return [
        _make_manifest_asset(
            exported.paths[key],
            provenance,
            {
                "asset_id": asset_id,
                "beat": target.beat,
                "series_uid": target.series_uid,
                "data_files": data_files,
                "hu_window": clip_win,
                "loaded_by_deck": loaded,
                "notes": notes,
            },
        )
        for key, asset_id, loaded, notes in specs
    ]


def _manifest_nodule_section(exported: ExportedCrop) -> dict[str, Any]:
    """Assemble full provenance metadata for one nodule (kept strictly in ``manifest.json``)."""
    target = exported.target
    center_irc: IrcTuple = exported.extraction["center_irc"]
    return {
        "series_uid": target.series_uid,
        "subset": exported.staged.subset_name,
        "subset_archive": exported.staged.subset_archive,
        "mhd_file": exported.staged.mhd_path.name,
        "raw_file": exported.staged.raw_path.name,
        "diameter_mm": target.diameter_mm,
        "score": target.score,
        "found": target.found,
        "threshold": target.threshold,
        "center_xyz_mm": list(target.center_xyz_mm),
        "center_irc": [int(center_irc.index), int(center_irc.row), int(center_irc.col)],
        "ct_shape_irc": exported.extraction["ct_shape_irc"],
        "voxel_spacing_xyz_mm": exported.extraction["voxel_spacing_xyz"],
        "origin_xyz_mm": exported.extraction["origin_xyz"],
        "hu_window": [CLIPPED_HU_WINDOW[0], CLIPPED_HU_WINDOW[1]],
        **target.extra_meta,
    }


def _assemble_manifest(
    eval_test: dict[str, Any],
    crops: tuple[ExportedCrop, ExportedCrop],
    deck_json_path: Path,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the complete Act II provenance ``manifest.json`` dictionary."""
    protag_crop, failure_crop = crops
    assets = _crop_asset_entries(protag_crop, provenance) + _crop_asset_entries(
        failure_crop, provenance
    )
    assets.append(
        _make_manifest_asset(
            deck_json_path,
            provenance,
            {
                "asset_id": "act2-crops-metadata",
                "beat": "07-08",
                "series_uid": None,
                "data_files": [provenance["eval_test_rel"], f"{TARGET_SUBSET}.zip"],
                "hu_window": [CLIPPED_HU_WINDOW[0], CLIPPED_HU_WINDOW[1]],
                "loaded_by_deck": True,
                "notes": "De-identified protagonist and failure-case crop metadata and scores (no series_uid).",
            },
        )
    )
    return {
        "schema_version": 1,
        "act": 2,
        "source_script": SOURCE_SCRIPT_REL,
        "git_commit": provenance["git_commit"],
        "date": provenance["export_date"],
        "timestamp_utc": provenance["timestamp_utc"],
        "seed": None,
        "run_name": eval_test["checkpoint"]["run_name"],
        "eval_test_source": provenance["eval_test_rel"],
        "threshold": float(eval_test["chosen_threshold"]["value"]),
        "threshold_source": str(eval_test["chosen_threshold"]["source"]),
        "data_files": {
            "eval_test_json": provenance["eval_test_rel"],
            "annotations_csv": "annotations.csv",
            "candidates_csv": provenance["candidates_csv"],
            "subset_archive": f"{TARGET_SUBSET}.zip",
        },
        "protagonist": _manifest_nodule_section(protag_crop),
        "failure_case": _manifest_nodule_section(failure_crop),
        "atlas_layout": _atlas_layout_dict(),
        "total_assets_bytes": sum(int(entry["size_bytes"]) for entry in assets),
        "assets": assets,
    }


def export_act2_assets(config: Act2ExportConfig) -> dict[str, Any]:
    """Export Act II subset9 protagonist and failure-case crops and return manifest dict."""
    eval_test = _load_eval_test(config.eval_test_path)
    protag_target = _resolve_protagonist_target(config.act1_manifest_path, eval_test)
    failure_target = _resolve_failure_target(config, eval_test)

    protag_crop = _export_single_target(protag_target, config)
    failure_crop = _export_single_target(failure_target, config)

    deck_payload = _build_deck_crops_payload(eval_test, protag_crop, failure_crop)
    deck_text = json.dumps(deck_payload, indent=2) + "\n"
    _assert_no_uids_in_text(
        deck_text, [protag_target.series_uid, failure_target.series_uid]
    )
    deck_json_path = config.output_dir / "act2_crops.json"
    write_json_atomic(deck_json_path, deck_payload)

    now_utc = datetime.now(timezone.utc)
    provenance = {
        "git_commit": _git_commit_sha(),
        "export_date": now_utc.strftime("%Y-%m-%d"),
        "timestamp_utc": now_utc.isoformat(),
        "candidates_csv": get_candidates_csv_filename(),
        "eval_test_rel": _repo_relative_path(config.eval_test_path),
    }
    manifest = _assemble_manifest(
        eval_test, (protag_crop, failure_crop), deck_json_path, provenance
    )
    manifest_path = write_json_atomic(config.output_dir / "manifest.json", manifest)

    total_dir_bytes = manifest["total_assets_bytes"] + manifest_path.stat().st_size
    if total_dir_bytes >= MAX_COMMITTED_BUDGET_BYTES:
        raise RuntimeError(
            f"Exported Act II crops exceed 5 MB budget: {total_dir_bytes:,} bytes."
        )
    return manifest


def format_export_summary(manifest: dict[str, Any], output_dir: Path) -> str:
    """Format a de-identified summary table of exported Act II subset9 crop assets."""
    protag = manifest["protagonist"]
    fail = manifest["failure_case"]
    lines = [
        "Act II Real-Data Crop Export Summary (de-identified)",
        "-" * 64,
        f"Run / threshold     : {manifest['run_name']} (t={manifest['threshold']:.6f})",
        f"Protagonist (B07)   : d={protag['diameter_mm']:.2f} mm, score={protag['score']:.4f}, "
        f"found={protag['found']}, irc={protag['center_irc']}",
        f"Failure case (B08)  : ordinal={fail['scan_ordinal']}, d={fail['diameter_mm']:.2f} mm, "
        f"score={fail['score']:.4f}, found={fail['found']}, irc={fail['center_irc']}",
        "-" * 64,
    ]
    for asset in manifest["assets"]:
        lines.append(f"  {asset['file']:<36} {asset['size_bytes']:>10,} bytes  (beat {asset['beat']})")
    manifest_bytes = (output_dir / "manifest.json").stat().st_size
    total_bytes = manifest["total_assets_bytes"] + manifest_bytes
    lines.append(f"  {'manifest.json':<36} {manifest_bytes:>10,} bytes")
    lines.append("-" * 64)
    lines.append(f"Total output size   : {total_bytes:,} bytes ({total_bytes / 1024:.1f} KiB)")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Act II subset9 real-image crop export."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    data_dir = args.data_dir.resolve()
    archive_dir = (args.archive_dir or args.data_dir).resolve()
    output_dir = args.output_dir.resolve()
    config = Act2ExportConfig(
        data_dir=data_dir,
        archive_dir=archive_dir,
        output_dir=output_dir,
        eval_test_path=args.eval_test.resolve(),
        act1_manifest_path=args.act1_manifest.resolve(),
    )
    manifest = export_act2_assets(config)
    print(format_export_summary(manifest, output_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
