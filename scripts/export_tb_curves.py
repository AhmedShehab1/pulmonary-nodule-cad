#!/usr/bin/env python3
"""Export per-epoch TensorBoard scalar curves to compact JSON files for Act II."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pulmonary_cad.utils.provenance import utc_now_iso, write_json_atomic

SOURCE_SCRIPT_REL = "scripts/export_tb_curves.py"
CURVE_METRICS: tuple[tuple[str, str], ...] = (
    ("loss", "loss/all"),
    ("correct_pos", "correct/pos"),
    ("correct_neg", "correct/neg"),
    ("recall", "pr/recall"),
    ("precision", "pr/precision"),
)
METRIC_UNITS: dict[str, str] = {
    "loss": "cross_entropy",
    "correct_pos": "percent_0_100",
    "correct_neg": "percent_0_100",
    "recall": "ratio_0_1",
    "precision": "ratio_0_1",
}
TB_SIZE_GUIDANCE: dict[str, int] = {
    "scalars": 0,
    "distributions": 1,
    "histograms": 1,
    "images": 1,
    "audio": 1,
    "tensors": 1,
}


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI parser for exporting TensorBoard training/validation curves."""
    parser = argparse.ArgumentParser(
        description=(
            "Read TensorBoard event files under an experiment-group directory and "
            "write per-epoch train/val scalar curves to compact JSON files."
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
        default=None,
        help="Output directory for curve JSON files (defaults to <runs-root>/_deck_export/curves).",
    )
    return parser


def _has_event_files(split_dir: Path) -> bool:
    """Return True when ``split_dir`` contains at least one TensorBoard event file."""
    return split_dir.is_dir() and any(split_dir.glob("events.out.tfevents.*"))


def _read_tag_scalars(
    accumulator: EventAccumulator,
    tag: str,
) -> tuple[dict[int, float], set[int]]:
    """Read finite scalar values and all observed steps for a single TB tag."""
    by_step: dict[int, float] = {}
    steps: set[int] = set()
    for event in accumulator.Scalars(tag):
        step = int(event.step)
        steps.add(step)
        value = float(event.value)
        if math.isfinite(value):
            by_step[step] = value
    return by_step, steps


def _read_split_scalars(split_dir: Path) -> tuple[dict[str, dict[int, float]], set[int]]:
    """Read target scalar series and all observed steps from one TB split directory."""
    if not _has_event_files(split_dir):
        return {}, set()

    accumulator = EventAccumulator(str(split_dir), size_guidance=TB_SIZE_GUIDANCE)
    accumulator.Reload()
    available_tags = set(accumulator.Tags().get("scalars", []))

    series: dict[str, dict[int, float]] = {}
    all_steps: set[int] = set()
    for field_name, tag in CURVE_METRICS:
        if tag not in available_tags:
            continue
        by_step, tag_steps = _read_tag_scalars(accumulator, tag)
        series[field_name] = by_step
        all_steps.update(tag_steps)
    return series, all_steps


def _metrics_at_step(series: dict[str, dict[int, float]], step: int) -> dict[str, float | None]:
    """Assemble the 5 requested curve metrics for a single global step."""
    return {
        field_name: series.get(field_name, {}).get(step)
        for field_name, _ in CURVE_METRICS
    }


def _read_run_metadata(run_dir: Path) -> dict[str, Any]:
    """Read optional provenance fields from ``run_summary.json`` if present."""
    summary_path = run_dir / "run_summary.json"
    if not summary_path.is_file():
        return {
            "run_name": run_dir.name,
            "comment": None,
            "seed": None,
            "status": None,
            "best_epoch": None,
        }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    config = summary.get("config") or {}
    best = summary.get("best") or {}
    return {
        "run_name": summary.get("run_name", run_dir.name),
        "comment": config.get("comment"),
        "seed": summary.get("seed"),
        "status": summary.get("status"),
        "best_epoch": best.get("epoch"),
    }


def extract_run_curves(run_dir: Path) -> dict[str, Any] | None:
    """Extract per-epoch train and val curves from ``run_dir/tb/{trn,val}``."""
    tb_dir = run_dir / "tb"
    if not tb_dir.is_dir():
        return None

    trn_series, trn_steps = _read_split_scalars(tb_dir / "trn")
    val_series, val_steps = _read_split_scalars(tb_dir / "val")
    ordered_steps = sorted(trn_steps | val_steps)
    if not ordered_steps:
        return None

    meta = _read_run_metadata(run_dir)
    epochs = [
        {
            "epoch": epoch_idx,
            "step": step,
            "train": _metrics_at_step(trn_series, step),
            "val": _metrics_at_step(val_series, step),
        }
        for epoch_idx, step in enumerate(ordered_steps, start=1)
    ]
    return {
        "schema_version": 1,
        "kind": "act2_tb_curves",
        "source_script": SOURCE_SCRIPT_REL,
        "exported_utc": utc_now_iso(),
        **meta,
        "tag_map": dict(CURVE_METRICS),
        "units": dict(METRIC_UNITS),
        "epochs": epochs,
    }


def export_tb_curves(runs_root: Path, dest: Path) -> dict[str, Any]:
    """Export curve JSONs for all runs under ``runs_root`` and write ``index.json``."""
    if not runs_root.is_dir():
        raise FileNotFoundError(f"Runs directory not found: {runs_root}")

    dest.mkdir(parents=True, exist_ok=True)
    index_entries: list[dict[str, Any]] = []
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        payload = extract_run_curves(run_dir)
        if payload is None:
            continue
        filename = f"{payload['run_name']}.json"
        write_json_atomic(dest / filename, payload)
        index_entries.append(
            {
                "run_name": payload["run_name"],
                "file": filename,
                "comment": payload["comment"],
                "seed": payload["seed"],
                "status": payload["status"],
                "epochs": len(payload["epochs"]),
                "best_epoch": payload["best_epoch"],
            }
        )

    index_payload = {
        "schema_version": 1,
        "kind": "act2_tb_curves_index",
        "source_script": SOURCE_SCRIPT_REL,
        "exported_utc": utc_now_iso(),
        "tag_map": dict(CURVE_METRICS),
        "runs": index_entries,
    }
    write_json_atomic(dest / "index.json", index_payload)
    return index_payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for TensorBoard curve JSON export."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    runs_root = args.runs_root.resolve()
    dest = (
        args.dest.resolve()
        if args.dest is not None
        else runs_root / "_deck_export" / "curves"
    )
    index = export_tb_curves(runs_root, dest)
    print(f"Exported TensorBoard curves for {len(index['runs'])} run(s) into {dest}")
    for entry in index["runs"]:
        print(f"  {entry['file']} ({entry['epochs']} epoch(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
