#!/usr/bin/env python3
"""Copy recorded classifier JSON summaries into presentation/assets/act-2/runs/."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

from pulmonary_cad.utils.provenance import utc_now_iso, write_json_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = REPO_ROOT / "presentation" / "assets" / "act-2" / "runs"
ALLOWED_SUMMARY_FILES: tuple[str, ...] = (
    "run_summary.json",
    "eval_val.json",
    "eval_test.json",
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for collecting run summary JSON files."""
    parser = argparse.ArgumentParser(
        description=(
            "Copy run_summary.json, eval_val.json, and eval_test.json from a training "
            "experiment group into presentation/assets/act-2/runs/ without copying "
            "checkpoints or TensorBoard logs."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--runs-root",
        type=Path,
        required=True,
        help="Experiment-group directory containing timestamped run subdirectories.",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST,
        help="Destination directory for collected JSON summaries and index.json.",
    )
    return parser


def collect_summaries(runs_root: Path, dest: Path) -> dict[str, Any]:
    """Copy allowed JSON summary files from each run dir under ``runs_root`` into ``dest``."""
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_root}")

    dest.mkdir(parents=True, exist_ok=True)
    index_entries: list[dict[str, Any]] = []

    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        summary_src = run_dir / "run_summary.json"
        if not summary_src.is_file():
            continue

        summary = json.loads(summary_src.read_text(encoding="utf-8"))
        target_dir = dest / run_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)

        copied_files: list[str] = []
        for filename in ALLOWED_SUMMARY_FILES:
            src_file = run_dir / filename
            if src_file.is_file():
                shutil.copy2(src_file, target_dir / filename)
                copied_files.append(filename)

        config = summary.get("config") or {}
        index_entries.append(
            {
                "run_name": summary.get("run_name", run_dir.name),
                "status": summary.get("status"),
                "comment": config.get("comment"),
                "seed": summary.get("seed"),
                "files": copied_files,
            }
        )

    index_payload = {
        "schema_version": 1,
        "kind": "act2_run_index",
        "updated_utc": utc_now_iso(),
        "runs": index_entries,
    }
    write_json_atomic(dest / "index.json", index_payload)
    return index_payload


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, collect JSON summaries, and print a short status line."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    index = collect_summaries(args.runs_root, args.dest)
    print(f"Collected {len(index['runs'])} run(s) into {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
