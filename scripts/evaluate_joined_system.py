#!/usr/bin/env python3
"""Evaluate U-Net + classifier on whole scans: validation, or subset9 exactly once.

Validation picks the scoring variant and its threshold. ``--split test --final-test`` then
applies both unchanged (``--settings-from joined_val.json``) after checking that the very same
checkpoints are used, and refuses to overwrite an existing test report.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from pulmonary_cad.config import get_candidates_csv_filename
from pulmonary_cad.data.datasets import HELDOUT_TEST_SUBSETS, getCt, getSeriesSubsetMap
from pulmonary_cad.data.masks import getAnnotationsByUid
from pulmonary_cad.data.seg_datasets import getSegSeriesList
from pulmonary_cad.inference.classify_candidates import loadClassifier, scoreCandidatesAllViews
from pulmonary_cad.inference.joined_report import (
    MAX_FP_PER_SCAN,
    THRESHOLD_RULE_TEXT,
    ScanResult,
    buildJoinedReport,
)
from pulmonary_cad.inference.seg_candidates import SegCandidateTuple, findScanCandidates
from pulmonary_cad.models import NoduleUNet2D, NoduleUNetEnsemble
from pulmonary_cad.utils.logging import configure_logging
from pulmonary_cad.utils.provenance import get_git_info, sha256_file, utc_now_iso, write_json_atomic

log = logging.getLogger("evaluate_joined_system")
DEFAULT_MANIFEST = Path(__file__).resolve().parent.parent / "presentation/assets/act-1/manifest.json"
TOP_K = 3


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--seg-run", type=Path, nargs="+", required=True, help="U-Net run folder(s) with best.pt")
    parser.add_argument("--merge", choices=NoduleUNetEnsemble.REDUCERS, help="How several U-Nets vote; required for more than one")
    parser.add_argument("--out-dir", type=Path, help="Default: the run folder, or a joined_<merge> folder next to the runs")
    parser.add_argument("--classifier-group", type=Path, required=True, help="Folder of Act II runs")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--final-test", action="store_true", help="Required for --split test")
    parser.add_argument("--settings-from", type=Path, help="joined_val.json holding the frozen settings")
    parser.add_argument("--seg-threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Keep validation and the one-time final test strictly apart."""
    is_test = args.split == "test"
    if is_test != args.final_test:
        parser.error("--split test and --final-test must be used together.")
    if is_test != (args.settings_from is not None):
        parser.error("--settings-from is required for, and only valid with, --split test.")
    if (len(args.seg_run) > 1) != (args.merge is not None):
        parser.error("--merge is required for, and only valid with, several --seg-run folders.")


def rank_classifier_runs(group: Path) -> list[Path]:
    """Act II runs, best first, by the pre-registered validation rule (STORY.md, Act II §7)."""
    ranked = []
    for val_file in sorted(group.glob("*/eval_val.json")):
        point = json.loads(val_file.read_text(encoding="utf-8"))["at_chosen_threshold"]
        key = (-point["nodules"]["recall"], -point["candidate_recall"], point["fp_per_scan"], val_file.parent.name)
        ranked.append((key, val_file.parent))
    return [run_dir for _, run_dir in sorted(ranked)]


def split_series(split: str) -> list[str]:
    """Sorted scans of the split; the test split is every ``subset9`` scan on disk and nothing else."""
    if split == "val":
        return getSegSeriesList(val_stride=10, isValSet_bool=True)
    subset_map = getSeriesSubsetMap()
    others = set(subset_map.values()) - set(HELDOUT_TEST_SUBSETS)
    if others:
        raise ValueError(f"The final test needs only {HELDOUT_TEST_SUBSETS} on disk, also found {sorted(others)}")
    return sorted(subset_map)


def load_unet(checkpoint_path: Path, device: torch.device) -> NoduleUNet2D:
    """Build the U-Net from a training ``best.pt`` in evaluation mode."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = NoduleUNet2D(base_channels=checkpoint["config"]["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def load_scout(seg_runs: Sequence[Path], merge: str | None, device: torch.device) -> torch.nn.Module:
    """One U-Net, or several read as one."""
    members = [load_unet(run_dir / "best.pt", device) for run_dir in seg_runs]
    return members[0] if merge is None else NoduleUNetEnsemble(members, merge).eval()


def describe_scout(seg_runs: Sequence[Path], merge: str | None) -> dict[str, Any]:
    """Names and checksums that pin down exactly which U-Net(s) made a report."""
    members = [{"run_name": run_dir.name, "sha256": sha256_file(run_dir / "best.pt")} for run_dir in seg_runs]
    return members[0] if merge is None else {"merge": merge, "members": members}


def output_dir(args: argparse.Namespace) -> Path:
    """Where the reports of this scout go."""
    if args.out_dir is not None:
        return args.out_dir
    return args.seg_run[0] if args.merge is None else args.seg_run[0].parent / f"joined_{args.merge}"


def _save_scan(path: Path, candidates: Sequence[SegCandidateTuple], views: np.ndarray) -> None:
    rows = [(*c.center_xyz, *c.center_irc, c.voxel_count, c.max_prob) for c in candidates]
    np.savez_compressed(path, rows=np.asarray(rows, dtype=np.float64).reshape(-1, 8), views=views)


def _load_scan(path: Path, uid: str) -> tuple[list[SegCandidateTuple], np.ndarray]:
    with np.load(path) as saved:
        rows, views = saved["rows"], saved["views"]
    candidates = [
        SegCandidateTuple(uid, tuple(map(float, r[:3])), tuple(map(float, r[3:6])), int(r[6]), float(r[7]))
        for r in rows
    ]
    return candidates, views


def scan_results(
    uids: Sequence[str],
    work_dir: Path,
    predict: Callable[[str], tuple[list[SegCandidateTuple], np.ndarray]],
) -> list[ScanResult]:
    """Predict every scan, one file per scan, so an interrupted run resumes where it stopped."""
    work_dir.mkdir(parents=True, exist_ok=True)
    annotations = getAnnotationsByUid()
    results = []
    for ordinal, uid in enumerate(uids):
        path = work_dir / f"scan_{ordinal:03d}.npz"
        if not path.is_file():
            _save_scan(path, *predict(uid))
            log.info("scan %d/%d done", ordinal + 1, len(uids))
        candidates, views = _load_scan(path, uid)
        results.append(ScanResult(candidates, views, annotations.get(uid, [])))
    return results


def load_frozen_settings(
    path: Path, checkpoints: dict[str, Any], seg_threshold: float
) -> tuple[str, dict[str, float]]:
    """Read the variant and thresholds chosen on validation, for exactly these checkpoints."""
    val = json.loads(path.read_text(encoding="utf-8"))
    if val.get("split") != "val":
        raise ValueError(f"--settings-from must be a validation report, got split={val.get('split')!r}")
    if val["checkpoints"] != checkpoints:
        raise ValueError("The checkpoints differ from the ones the validation report was made with")
    if val["seg_threshold"] != seg_threshold:
        raise ValueError(f"--seg-threshold must stay {val['seg_threshold']}, got {seg_threshold}")
    thresholds = {name: v["at_threshold"]["threshold"] for name, v in val["variants"].items()}
    return val["selected_variant"], thresholds


def _protagonist_ordinal(manifest: Path, uids: Sequence[str]) -> int | None:
    if not manifest.is_file():
        return None
    uid = json.loads(manifest.read_text(encoding="utf-8"))["protagonist"]["series_uid"]
    if uid not in uids:
        return None
    return list(uids).index(uid)


def run(args: argparse.Namespace) -> Path:
    """Run one split and write ``joined_<split>.json`` into the output folder."""
    out_dir = output_dir(args)
    out_path = out_dir / f"joined_{args.split}.json"
    if args.split == "test" and out_path.exists():
        raise FileExistsError(f"The final test runs once; {out_path} already exists")

    classifier_runs = rank_classifier_runs(args.classifier_group)[:TOP_K]
    classifier_paths = [run_dir / "checkpoints" / "best.pt" for run_dir in classifier_runs]
    checkpoints = {
        "unet": describe_scout(args.seg_run, args.merge),
        "classifiers": [
            {"run_name": run_dir.name, "sha256": sha256_file(path)}
            for run_dir, path in zip(classifier_runs, classifier_paths)
        ],
    }
    frozen = None
    if args.split == "test":
        frozen = load_frozen_settings(args.settings_from, checkpoints, args.seg_threshold)
        log.warning("FINAL TEST of the joined system on held-out subset9: pre-registered to run ONCE.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scout = load_scout(args.seg_run, args.merge, device)
    classifiers = [loadClassifier(path, device) for path in classifier_paths]

    def predict(uid: str) -> tuple[list[SegCandidateTuple], np.ndarray]:
        found = findScanCandidates(scout, uid, (args.seg_threshold,), args.batch_size)
        candidates = found[args.seg_threshold]
        return candidates, scoreCandidatesAllViews(classifiers, getCt(uid), candidates)

    uids = split_series(args.split)
    scans = scan_results(uids, out_dir / f"joined_{args.split}_scans", predict)
    report = {
        "schema_version": 1,
        "kind": "joined_system_evaluation",
        "split": args.split,
        "final_test": args.final_test,
        "created_utc": utc_now_iso(),
        "git": get_git_info(),
        "checkpoints": checkpoints,
        "seg_threshold": args.seg_threshold,
        "hit_rule": "candidate centre within diameter_mm / 2 of the annotated centre (LUNA16)",
        "threshold_rule": {"text": THRESHOLD_RULE_TEXT, "max_fp_per_scan": MAX_FP_PER_SCAN},
        "split_source_csv": get_candidates_csv_filename(),
        **buildJoinedReport(scans, frozen, _protagonist_ordinal(args.manifest, uids)),
    }
    return write_json_atomic(out_path, report)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, enforce the final-test guards, and write the report."""
    configure_logging()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    print(run(args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
