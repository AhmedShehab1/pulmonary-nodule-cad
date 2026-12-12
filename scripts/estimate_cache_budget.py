#!/usr/bin/env python3
"""Project V2 candidate counts and disk usage for LUNA16 subsets without extracting zips."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from pulmonary_cad.config import (
    get_candidates_csv_filename,
    get_luna_cache_dir,
    get_luna_data_dir,
)
from pulmonary_cad.data.datasets import (
    HELDOUT_TEST_SUBSETS,
    LEGACY_FLOAT32_CACHE_SCOPES,
    get_raw_cache_scope,
)
from pulmonary_cad.utils.provenance import utc_now_iso, write_json_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "presentation" / "assets" / "act-1" / "manifest.json"
DEFAULT_ARCHIVE_DIR = Path("/content/drive/MyDrive/luna16")
BYTES_PER_GIB = float(1 << 30)
BYTES_PER_MIB = float(1 << 20)


@dataclass(frozen=True)
class SubsetInventory:
    """Scan count, extracted size, and V2 candidate counts for one subset."""

    name: str
    source: str
    already_extracted: bool
    scan_count: int
    extracted_bytes: int
    candidates_total: int
    candidates_positive: int
    series_uids: frozenset[str]


@dataclass(frozen=True)
class CacheRateProjection:
    """Measured float32 and projected int16 bytes-per-candidate rates."""

    reference_candidates: int
    reference_mib: float
    crop_shape: tuple[int, int, int]
    f32_measured_bytes: float
    overhead_bytes: float
    i16_upper_bytes: float


def project_bytes_per_candidate(
    reference_candidates: int,
    reference_mib: float,
    crop_shape: Sequence[int] = (32, 48, 48),
) -> CacheRateProjection:
    """Derive float32 measured rate, per-entry overhead, and conservative int16 upper bound.

    Defaults (56,938 candidates in 16,312 MiB) trace to the subset0 V1 float32 run.
    The int16 upper bound credits zero gzip compression on top of the 2x dtype halving.
    """
    if reference_candidates <= 0 or reference_mib <= 0:
        raise ValueError("reference_candidates and reference_mib must be positive.")
    shape = (int(crop_shape[0]), int(crop_shape[1]), int(crop_shape[2]))
    voxels = math.prod(shape)
    f32_measured = (reference_mib * BYTES_PER_MIB) / reference_candidates
    overhead = f32_measured - (voxels * 4)
    i16_upper = (voxels * 2) + overhead
    return CacheRateProjection(
        reference_candidates=reference_candidates,
        reference_mib=float(reference_mib),
        crop_shape=shape,
        f32_measured_bytes=f32_measured,
        overhead_bytes=overhead,
        i16_upper_bytes=i16_upper,
    )


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _inspect_extracted_subset(
    subset_dir: Path,
) -> tuple[frozenset[str], int] | None:
    """Return ``(series_uids, bytes)`` when ``subset_dir`` contains extracted ``.mhd`` scans."""
    if not subset_dir.is_dir():
        return None
    mhd_files = sorted(subset_dir.glob("*.mhd"))
    if not mhd_files:
        return None
    uids = frozenset(p.stem for p in mhd_files)
    raw_bytes = sum(
        p.stat().st_size
        for ext in ("*.mhd", "*.raw")
        for p in subset_dir.glob(ext)
        if p.is_file()
    )
    return uids, raw_bytes


def _inspect_zip_subset(zip_path: Path) -> tuple[frozenset[str], int]:
    """Read series UIDs and uncompressed scan bytes from a zip central directory."""
    uids_set: set[str] = set()
    extracted_bytes = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_name = Path(info.filename).name
            if member_name.endswith(".mhd"):
                uids_set.add(Path(member_name).stem)
                extracted_bytes += info.file_size
            elif member_name.endswith(".raw"):
                extracted_bytes += info.file_size
    return frozenset(uids_set), extracted_bytes


def inspect_subset_scans(
    subset_name: str,
    data_dir: Path,
    archive_dir: Path,
) -> tuple[frozenset[str], int, bool, str]:
    """Return ``(series_uids, extracted_bytes, already_extracted, source)`` for one subset."""
    subset_dir = data_dir / subset_name
    extracted = _inspect_extracted_subset(subset_dir)
    if extracted is not None:
        return extracted[0], extracted[1], True, "extracted"

    zip_path = archive_dir / f"{subset_name}.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(
            f"Subset {subset_name!r} not found at {subset_dir} or {zip_path}."
        )
    uids, raw_bytes = _inspect_zip_subset(zip_path)
    return uids, raw_bytes, False, "zip"


def count_candidates_per_subset(
    csv_path: Path,
    uid_to_subset: Mapping[str, str],
) -> tuple[dict[str, int], dict[str, int]]:
    """Count total and positive candidate rows per subset from ``candidates_V2.csv``."""
    totals: dict[str, int] = {}
    positives: dict[str, int] = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            subset_name = uid_to_subset.get(row[0])
            if subset_name is None:
                continue
            totals[subset_name] = totals.get(subset_name, 0) + 1
            if int(row[4]) == 1:
                positives[subset_name] = positives.get(subset_name, 0) + 1
    return totals, positives


def _resolve_candidates_csv(data_dir: Path, archive_dir: Path) -> Path:
    filename = get_candidates_csv_filename()
    for root in (data_dir, archive_dir):
        candidate = root / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{filename!r} not found under {data_dir} or {archive_dir}."
    )


def _find_legacy_caches(cache_dir: Path) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for scope in LEGACY_FLOAT32_CACHE_SCOPES:
        scope_dir = cache_dir / scope
        if scope_dir.is_dir():
            size_bytes = _dir_size_bytes(scope_dir)
            found.append(
                {
                    "scope": scope,
                    "path": str(scope_dir),
                    "bytes": size_bytes,
                    "gib": round(size_bytes / BYTES_PER_GIB, 2),
                }
            )
    return found


def compute_budget_scenarios(
    inventories: Sequence[SubsetInventory],
    rates: CacheRateProjection,
    existing_i16_bytes: int,
    headroom_gib: float,
) -> dict[str, Any]:
    """Compute Scenario A (all scans kept) and Scenario B (rolling .raw deletion)."""
    total_cands = sum(s.candidates_total for s in inventories)
    total_extracted = sum(s.extracted_bytes for s in inventories)
    additional_all_scans = sum(
        s.extracted_bytes for s in inventories if not s.already_extracted
    )
    largest_subset = max((s.extracted_bytes for s in inventories), default=0)
    largest_unextracted = max(
        (s.extracted_bytes for s in inventories if not s.already_extracted), default=0
    )

    f32_cache_bytes = total_cands * rates.f32_measured_bytes
    i16_cache_bytes = total_cands * rates.i16_upper_bytes
    additional_cache = max(0.0, i16_cache_bytes - existing_i16_bytes)
    headroom_bytes = headroom_gib * BYTES_PER_GIB

    return {
        "total_candidates": total_cands,
        "total_positives": sum(s.candidates_positive for s in inventories),
        "total_scans": sum(s.scan_count for s in inventories),
        "total_extracted_bytes": total_extracted,
        "f32_cache_bytes": f32_cache_bytes,
        "i16_cache_upper_bytes": i16_cache_bytes,
        "existing_i16_cache_bytes": existing_i16_bytes,
        "additional_cache_bytes": additional_cache,
        "headroom_bytes": headroom_bytes,
        "scenario_a_all_scans": {
            "total_footprint_bytes": i16_cache_bytes + total_extracted + headroom_bytes,
            "additional_needed_bytes": (
                additional_cache + additional_all_scans + headroom_bytes
            ),
        },
        "scenario_b_rolling_delete_raw": {
            "total_footprint_bytes": i16_cache_bytes + largest_subset + headroom_bytes,
            "additional_needed_bytes": (
                additional_cache + largest_unextracted + headroom_bytes
            ),
        },
    }


def evaluate_verdict(
    free_bytes: int | None,
    scenario_a_needed: float,
    scenario_b_needed: float,
) -> tuple[int, str, str]:
    """Return ``(exit_code, status, message)`` for the given free disk space."""
    if free_bytes is None:
        return 0, "NO_FREE_PATH", "No --free-path supplied; projection only."
    free_gib = free_bytes / BYTES_PER_GIB
    a_gib = scenario_a_needed / BYTES_PER_GIB
    b_gib = scenario_b_needed / BYTES_PER_GIB
    if free_bytes >= scenario_a_needed:
        return (
            0,
            "FITS_ALL",
            f"OK: Scenario A (all extracted scans + int16 cache + headroom) needs "
            f"{a_gib:.1f} GiB, free {free_gib:.1f} GiB.",
        )
    if free_bytes >= scenario_b_needed:
        return (
            3,
            "FITS_ROLLING_ONLY",
            f"ROLLING ONLY: Scenario A needs {a_gib:.1f} GiB (> {free_gib:.1f} GiB free), "
            f"but Scenario B (delete .raw after warming each subset) needs {b_gib:.1f} GiB.",
        )
    return (
        2,
        "DOES_NOT_FIT",
        f"STOP: need {b_gib:.1f} GiB (rolling) / {a_gib:.1f} GiB (all scans), "
        f"free {free_gib:.1f} GiB. Free disk space or reduce subsets before proceeding.",
    )


def _load_protagonist_uid(manifest_path: Path | None) -> str | None:
    if manifest_path is None or not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    uid = (manifest.get("protagonist") or {}).get("series_uid")
    return str(uid) if uid else None


def _is_uid_in_subset9(uid: str, data_dir: Path, archive_dir: Path) -> bool | None:
    try:
        s9_uids, _, _, _ = inspect_subset_scans("subset9", data_dir, archive_dir)
    except FileNotFoundError:
        return None
    return uid in s9_uids


def _check_protagonist_isolation(
    manifest_path: Path | None,
    inventories: Sequence[SubsetInventory],
    data_dir: Path,
    archive_dir: Path,
) -> dict[str, Any]:
    """Confirm Act I protagonist is absent from requested subsets and lives in subset9."""
    protag_uid = _load_protagonist_uid(manifest_path)
    if protag_uid is None:
        return {"checked": False, "in_requested_subsets": None, "in_subset9": None}

    in_requested = [s.name for s in inventories if protag_uid in s.series_uids]
    if in_requested:
        raise RuntimeError(
            f"Held-out Act I protagonist found in requested training subsets: {in_requested}"
        )
    return {
        "checked": True,
        "in_requested_subsets": False,
        "in_subset9": _is_uid_in_subset9(protag_uid, data_dir, archive_dir),
    }


def _collect_subset_inventories(
    subset_indices: Sequence[int],
    data_dir: Path,
    archive_dir: Path,
) -> list[SubsetInventory]:
    """Inspect all requested subsets and count their V2 candidates."""
    raw_scans: list[tuple[str, frozenset[str], int, bool, str]] = []
    uid_to_subset: dict[str, str] = {}
    for idx in subset_indices:
        name = f"subset{idx}"
        if name in HELDOUT_TEST_SUBSETS:
            raise ValueError(
                f"Refusing to include held-out test subset {name!r} in training budget."
            )
        uids, extracted_bytes, already_extracted, source = inspect_subset_scans(
            name, data_dir, archive_dir
        )
        raw_scans.append((name, uids, extracted_bytes, already_extracted, source))
        for uid in uids:
            uid_to_subset[uid] = name

    csv_path = _resolve_candidates_csv(data_dir, archive_dir)
    totals, positives = count_candidates_per_subset(csv_path, uid_to_subset)
    return [
        SubsetInventory(
            name=name,
            source=source,
            already_extracted=already_extracted,
            scan_count=len(uids),
            extracted_bytes=extracted_bytes,
            candidates_total=totals.get(name, 0),
            candidates_positive=positives.get(name, 0),
            series_uids=uids,
        )
        for name, uids, extracted_bytes, already_extracted, source in raw_scans
    ]


def _print_summary(report: dict[str, Any]) -> None:
    """Print a compact human-readable disk budget table and verdict."""
    print(f"{'Subset':<9} {'Src':<9} {'Scans':>6} {'V2 Cands':>10} {'Pos':>5} {'Scans GiB':>10}")
    print("-" * 55)
    for item in report["subsets"]:
        print(
            f"{item['name']:<9} {item['source']:<9} {item['scans']:>6d} "
            f"{item['candidates_total']:>10,d} {item['candidates_positive']:>5d} "
            f"{item['extracted_gib']:>10.2f}"
        )
    print("-" * 55)
    proj = report["projection"]
    print(
        f"TOTAL              {proj['total_scans']:>6d} {proj['total_candidates']:>10,d} "
        f"{proj['total_positives']:>5d} {proj['total_extracted_gib']:>10.2f}"
    )
    print()
    rates = report["rates"]
    print(
        f"Rate float32 measured : {rates['f32_measured_bytes']:.2f} B/cand "
        f"(projected {proj['f32_cache_gib']:.2f} GiB)"
    )
    print(
        f"Rate int16 upper bound: {rates['i16_upper_bytes']:.2f} B/cand "
        f"(projected {proj['i16_cache_upper_gib']:.2f} GiB, no gzip credit)"
    )
    print(
        f"Scenario A (all scans): +{proj['scenario_a_additional_gib']:.2f} GiB needed "
        f"(total {proj['scenario_a_total_gib']:.2f} GiB incl. headroom)"
    )
    print(
        f"Scenario B (rolling)  : +{proj['scenario_b_additional_gib']:.2f} GiB needed "
        f"(total {proj['scenario_b_total_gib']:.2f} GiB incl. headroom)"
    )
    if report["legacy_float32_caches"]:
        print("Legacy float32 cache scopes (safe to delete):")
        for entry in report["legacy_float32_caches"]:
            print(f"  - {entry['path']} ({entry['gib']:.2f} GiB)")
    protag = report["protagonist_check"]
    print(
        f"Protagonist check     : checked={protag['checked']} "
        f"in_requested={protag['in_requested_subsets']} in_subset9={protag['in_subset9']}"
    )
    print(f"VERDICT [{report['verdict']['status']}]: {report['verdict']['message']}")


def _add_path_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(get_luna_data_dir()),
        help="Directory holding CSVs and optional extracted subsetN directories.",
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=DEFAULT_ARCHIVE_DIR,
        help="Directory containing subset*.zip archives (and CSV fallbacks).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(get_luna_cache_dir()),
        help="Cache root directory checked for existing int16 and legacy float32 caches.",
    )
    parser.add_argument(
        "--free-path",
        type=Path,
        default=None,
        help="Filesystem path to check free disk space against (e.g. /content).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Act I manifest JSON used to verify protagonist isolation in subset9.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save the machine-readable budget JSON.",
    )


def _add_projection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--subsets",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4, 5],
        help="Subset numbers to include in the training budget.",
    )
    parser.add_argument(
        "--reference-candidates",
        type=int,
        default=56_938,
        help="Candidate count from the subset0 V1 float32 reference cache run.",
    )
    parser.add_argument(
        "--reference-mib",
        type=float,
        default=16_312.0,
        help="Cache size in MiB from the subset0 V1 float32 reference cache run.",
    )
    parser.add_argument(
        "--crop-shape",
        nargs=3,
        type=int,
        default=[32, 48, 48],
        metavar=("D", "H", "W"),
        help="3D candidate crop dimensions in voxels.",
    )
    parser.add_argument(
        "--headroom-gib",
        type=float,
        default=10.0,
        help="Required free disk safety margin in GiB.",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for LUNA16 cache budget estimation."""
    parser = argparse.ArgumentParser(
        description="Estimate V2 candidate count and disk budget for LUNA16 subsets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_path_args(parser)
    _add_projection_args(parser)
    return parser


def _gib(num_bytes: float) -> float:
    return round(num_bytes / BYTES_PER_GIB, 2)


def _format_projection_block(
    scenarios: dict[str, Any],
    existing_i16: int,
    headroom_gib: float,
    free_bytes: int | None,
) -> dict[str, Any]:
    sc_a = scenarios["scenario_a_all_scans"]
    sc_b = scenarios["scenario_b_rolling_delete_raw"]
    return {
        "total_scans": scenarios["total_scans"],
        "total_candidates": scenarios["total_candidates"],
        "total_positives": scenarios["total_positives"],
        "total_extracted_gib": _gib(scenarios["total_extracted_bytes"]),
        "f32_cache_gib": _gib(scenarios["f32_cache_bytes"]),
        "i16_cache_upper_gib": _gib(scenarios["i16_cache_upper_bytes"]),
        "existing_i16_cache_gib": _gib(existing_i16),
        "headroom_gib": float(headroom_gib),
        "scenario_a_total_gib": _gib(sc_a["total_footprint_bytes"]),
        "scenario_a_additional_gib": _gib(sc_a["additional_needed_bytes"]),
        "scenario_b_total_gib": _gib(sc_b["total_footprint_bytes"]),
        "scenario_b_additional_gib": _gib(sc_b["additional_needed_bytes"]),
        "free_gib": _gib(free_bytes) if free_bytes is not None else None,
    }


def _format_subset_entries(inventories: Sequence[SubsetInventory]) -> list[dict[str, Any]]:
    return [
        {
            "name": s.name,
            "source": s.source,
            "already_extracted": s.already_extracted,
            "scans": s.scan_count,
            "extracted_bytes": s.extracted_bytes,
            "extracted_gib": _gib(s.extracted_bytes),
            "candidates_total": s.candidates_total,
            "candidates_positive": s.candidates_positive,
        }
        for s in inventories
    ]


def build_budget_report(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Compute the full disk budget report and verdict exit code."""
    inventories = _collect_subset_inventories(
        args.subsets, args.data_dir, args.archive_dir
    )
    rates = project_bytes_per_candidate(
        args.reference_candidates, args.reference_mib, args.crop_shape
    )
    active_scope = get_raw_cache_scope()
    existing_i16 = _dir_size_bytes(args.cache_dir / active_scope)
    scenarios = compute_budget_scenarios(
        inventories, rates, existing_i16, args.headroom_gib
    )
    free_bytes = (
        shutil.disk_usage(args.free_path).free if args.free_path is not None else None
    )
    exit_code, status, message = evaluate_verdict(
        free_bytes,
        scenarios["scenario_a_all_scans"]["additional_needed_bytes"],
        scenarios["scenario_b_rolling_delete_raw"]["additional_needed_bytes"],
    )
    report = {
        "schema_version": 1,
        "kind": "disk_budget_estimate",
        "created_utc": utc_now_iso(),
        "candidates_csv": get_candidates_csv_filename(),
        "active_cache_scope": active_scope,
        "rates": {
            "reference_candidates": rates.reference_candidates,
            "reference_mib": rates.reference_mib,
            "crop_shape": list(rates.crop_shape),
            "f32_measured_bytes": round(rates.f32_measured_bytes, 2),
            "overhead_bytes": round(rates.overhead_bytes, 2),
            "i16_upper_bytes": round(rates.i16_upper_bytes, 2),
        },
        "subsets": _format_subset_entries(inventories),
        "projection": _format_projection_block(
            scenarios, existing_i16, args.headroom_gib, free_bytes
        ),
        "legacy_float32_caches": _find_legacy_caches(args.cache_dir),
        "protagonist_check": _check_protagonist_isolation(
            args.manifest, inventories, args.data_dir, args.archive_dir
        ),
        "verdict": {
            "exit_code": exit_code,
            "status": status,
            "message": message,
        },
    }
    return report, exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, print disk budget projection, and exit with verdict code."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    report, exit_code = build_budget_report(args)
    _print_summary(report)
    if args.json_out is not None:
        write_json_atomic(args.json_out, report)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
