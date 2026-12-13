#!/usr/bin/env python3
"""Evaluate a trained NoduleClassifier3D checkpoint on validation or held-out subset9."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from pulmonary_cad.config import get_candidates_csv_filename, get_runs_dir
from pulmonary_cad.data.datasets import (
    LunaDataset,
    getAnnotations,
    getSeriesSubsetMap,
    summarize_candidates,
)
from pulmonary_cad.models import NoduleClassifier3D
from pulmonary_cad.training.evaluation import (
    EvaluationInputs,
    ProtagonistSpec,
    ReportMetadata,
    build_report,
)
from pulmonary_cad.utils.logging import configure_logging
from pulmonary_cad.utils.provenance import get_git_info, sha256_file, write_json_atomic

log = logging.getLogger("evaluate_classifier" if __name__ == "__main__" else __name__)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "presentation" / "assets" / "act-1" / "manifest.json"


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for classifier validation and final-test evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a classifier checkpoint on validation or the held-out subset9 "
            "test split and emit a de-identified JSON report."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the model checkpoint (e.g. <run_dir>/checkpoints/best.pt).",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        required=True,
        help="Dataset split to evaluate ('val' or held-out 'test').",
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Required explicit confirmation when running --split test on subset9.",
    )
    parser.add_argument(
        "--threshold-from",
        type=Path,
        default=None,
        help="Validation evaluation JSON supplying the fixed threshold for --split test.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (defaults to <run_dir>/eval_<split>.json).",
    )
    parser.add_argument(
        "--run-summary",
        type=Path,
        default=None,
        help="Optional run_summary.json path (defaults to <run_dir>/run_summary.json if present).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Act I manifest JSON used to score the protagonist scan without exposing UIDs.",
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Inference batch size.")
    parser.add_argument(
        "--num-workers", type=int, default=4, help="DataLoader worker process count."
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device string (defaults to cuda if available, else cpu).",
    )
    return parser


def _validate_cli_args(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """Enforce strict separation between validation and one-time final-test evaluation."""
    if args.split == "test":
        if not args.final_test:
            parser.error("--split test requires the explicit --final-test flag.")
        if args.threshold_from is None:
            parser.error("--split test requires --threshold-from pointing to eval_val.json.")
        return
    if args.final_test:
        parser.error("--final-test can only be used with --split test.")
    if args.threshold_from is not None:
        parser.error("--threshold-from is only valid with --split test.")


def _load_external_threshold(
    threshold_path: Path,
    checkpoint_sha256: str,
) -> tuple[float, str]:
    """Load and validate the frozen validation threshold for a test-set evaluation."""
    val_report = json.loads(threshold_path.read_text(encoding="utf-8"))
    if val_report.get("split") != "val":
        raise ValueError(
            f"--threshold-from must reference a 'val' report, got split={val_report.get('split')!r}"
        )
    ref_sha = val_report.get("checkpoint", {}).get("sha256")
    if ref_sha != checkpoint_sha256:
        raise ValueError(
            "Checkpoint SHA-256 mismatch between --checkpoint and --threshold-from: "
            f"{checkpoint_sha256} != {ref_sha}"
        )
    value = float(val_report["chosen_threshold"]["value"])
    return value, f"validation:{threshold_path.name}"


def _load_protagonist_spec(manifest_path: Path | None) -> ProtagonistSpec | None:
    """Read the Act I protagonist UID and annotation coordinates from manifest.json."""
    if manifest_path is None or not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protag = manifest.get("protagonist")
    if not protag:
        return None
    coords = protag["annotation_xyz_mm"]
    return ProtagonistSpec(
        series_uid=str(protag["series_uid"]),
        annotation_xyz_mm=(float(coords[0]), float(coords[1]), float(coords[2])),
    )


def _load_run_summary(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _build_split_dataset(
    split: str,
    ckpt_cfg: dict[str, Any],
    run_summary: dict[str, Any] | None,
) -> LunaDataset:
    """Instantiate the deterministic evaluation dataset and verify validation scan counts."""
    if split == "test":
        return LunaDataset(heldout_test=True, sortby_str="series_uid")

    val_stride = int(ckpt_cfg["val_stride"])
    dataset = LunaDataset(
        val_stride=val_stride, isValSet_bool=True, sortby_str="series_uid"
    )
    if run_summary is not None:
        recorded_val = (run_summary.get("data") or {}).get("val")
        if recorded_val is not None:
            expected_scans = int(recorded_val["series_count"])
            actual_scans = len({c.series_uid for c in dataset.candidateInfo_list})
            if actual_scans != expected_scans:
                raise ValueError(
                    f"Validation scan count mismatch against run_summary.json: "
                    f"on-disk val has {actual_scans} scans, recorded {expected_scans}."
                )
    return dataset


def _score_dataset(
    model: NoduleClassifier3D,
    dataset: LunaDataset,
    device: torch.device,
    args: argparse.Namespace,
) -> np.ndarray:
    """Run deterministic float32 inference and assert alignment with ``candidateInfo_list``."""
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )
    score_chunks: list[np.ndarray] = []
    offset = 0
    model.eval()

    with torch.inference_mode():
        for batch in tqdm(loader, desc="Evaluating"):
            inputs, _labels, series_uids, _centers = batch
            batch_len = len(series_uids)
            expected_uids = [
                c.series_uid
                for c in dataset.candidateInfo_list[offset : offset + batch_len]
            ]
            if list(series_uids) != expected_uids:
                raise AssertionError(
                    f"Inference batch alignment mismatch at offset {offset}."
                )
            offset += batch_len

            inputs_dev = inputs.to(device=device, dtype=torch.float32)
            _logits, probs = model(inputs_dev)
            score_chunks.append(probs[:, 1].detach().float().cpu().numpy())

    if not score_chunks:
        return np.empty((0,), dtype=np.float32)
    return np.concatenate(score_chunks, axis=0).astype(np.float32)


def _checkpoint_display_path(checkpoint_path: Path) -> str:
    """Return a clean relative path under runs_dir when possible, else the filename."""
    try:
        return str(checkpoint_path.resolve().relative_to(get_runs_dir().resolve()))
    except ValueError:
        return checkpoint_path.name


def _resolve_device(device_str: str | None) -> torch.device:
    if device_str:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model_from_checkpoint(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> NoduleClassifier3D:
    model = NoduleClassifier3D(
        conv_channels=int(checkpoint["config"]["conv_channels"])
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model


def _prepare_test_guard(
    args: argparse.Namespace,
    out_path: Path,
    ckpt_sha256: str,
) -> tuple[float | None, str]:
    """Verify no-overwrite, log final-test warning, and load the frozen val threshold."""
    if args.split != "test":
        return None, "validation_fp_budget"
    if out_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing final-test report: {out_path}"
        )
    log.warning(
        "Running FINAL TEST evaluation on held-out subset9 — pre-registered "
        "to run ONCE for the single selected checkpoint."
    )
    return _load_external_threshold(args.threshold_from, ckpt_sha256)


def _build_report_metadata(
    args: argparse.Namespace,
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    split_summary: dict[str, Any],
) -> ReportMetadata:
    run_dir = checkpoint_path.parent.parent
    summary_path = (
        args.run_summary
        if args.run_summary is not None
        else run_dir / "run_summary.json"
    )
    run_summary = _load_run_summary(summary_path)
    run_name = (
        run_summary["run_name"]
        if run_summary and "run_name" in run_summary
        else run_dir.name
    )
    return ReportMetadata(
        split=args.split,
        final_test=bool(args.final_test),
        git_info=get_git_info(),
        checkpoint={
            "path": _checkpoint_display_path(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "epoch": int(checkpoint.get("epoch", -1)),
            "run_name": run_name,
        },
        data_info={
            "candidates_csv": get_candidates_csv_filename(),
            "subsets": split_summary["subsets"],
        },
    )


def run_evaluation(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    """Execute evaluation for validated CLI ``args`` and atomically save the report."""
    checkpoint_path = args.checkpoint.resolve()
    run_dir = checkpoint_path.parent.parent
    out_path = args.out if args.out is not None else run_dir / f"eval_{args.split}.json"
    ckpt_sha256 = sha256_file(checkpoint_path)
    external_threshold, threshold_source = _prepare_test_guard(
        args, out_path, ckpt_sha256
    )

    device = _resolve_device(args.device)
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    summary_path = (
        args.run_summary
        if args.run_summary is not None
        else run_dir / "run_summary.json"
    )
    dataset = _build_split_dataset(
        args.split, checkpoint["config"], _load_run_summary(summary_path)
    )
    model = _load_model_from_checkpoint(checkpoint, device)
    scores = _score_dataset(model, dataset, device, args)

    split_summary = summarize_candidates(dataset.candidateInfo_list, getSeriesSubsetMap())
    scan_uids = tuple(sorted({c.series_uid for c in dataset.candidateInfo_list}))
    inputs = EvaluationInputs(
        candidates=dataset.candidateInfo_list,
        scores=scores,
        annotations=getAnnotations(),
        scan_uids=scan_uids,
        protagonist=_load_protagonist_spec(args.manifest),
    )
    metadata = _build_report_metadata(args, checkpoint_path, checkpoint, split_summary)
    report = build_report(
        inputs,
        metadata,
        external_threshold=external_threshold,
        threshold_source=threshold_source,
    )
    written_path = write_json_atomic(out_path, report)
    log.info("Wrote %s evaluation report to %s", args.split, written_path)
    return report, written_path


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, enforce test-set guards, and write the evaluation JSON."""
    configure_logging()
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _validate_cli_args(parser, args)
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
