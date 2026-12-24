#!/usr/bin/env python3
"""Export a real CT tile for every annotated nodule of a split (`presentation/assets/story/`).

Validation tiles also carry which Act II runs found the nodule. Those flags are recomputed from
the checkpoints at each run's recorded threshold and must add up to the recorded
``eval_val.json`` count, otherwise the export fails. For the test split only tiles are
exported: ``subset9`` is never scored again here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from export_story_volume import save_webp, tile_atlas, window8

from pulmonary_cad.data.coordinates import xyz2irc
from pulmonary_cad.data.datasets import getAnnotations, getCandidateInfoList, getCt, getCtRawCandidate, getSeriesSubsetMap
from pulmonary_cad.data.seg_datasets import getSegSeriesList
from pulmonary_cad.inference.classify_candidates import CLASSIFIER_CROP_IRC, loadClassifier
from pulmonary_cad.utils.provenance import get_git_info, utc_now_iso, write_json_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent
TILE = 48
COLUMNS = 15


def tile_around(hu_a: np.ndarray, center_irc: Sequence[int], size: int = TILE) -> np.ndarray:
    """The ``size`` x ``size`` axial patch around a voxel; outside the scan is air."""
    index, row, col = (int(v) for v in center_irc)
    half = size // 2
    index = min(max(index, 0), hu_a.shape[0] - 1)
    padded = np.pad(hu_a[index], half, constant_values=-1000)
    return padded[row : row + size, col : col + size]


def split_nodules(uids: Sequence[str]) -> list[tuple[str, int, tuple[float, float, float], float]]:
    """``(uid, scan_ordinal, center_xyz, diameter)`` for every annotated nodule, in report order."""
    annotations = getAnnotations()
    return [(uid, i, center, diam) for i, uid in enumerate(uids) for center, diam in annotations.get(uid, [])]


def matching_centers(uid: str, center: Sequence[float], diameter: float) -> list[tuple[float, float, float]]:
    """Positive list entries on this nodule, by Act II's ``diameter / 4`` box rule."""
    return [
        c.center_xyz
        for c in getCandidateInfoList()
        if c.isNodule_bool
        and c.series_uid == uid
        and all(abs(a - b) <= diameter / 4 for a, b in zip(c.center_xyz, center))
    ]


def best_score(model: torch.nn.Module, uid: str, centers: Sequence[Sequence[float]], device: torch.device) -> float:
    """Highest classifier score over the given positions; 0 when there are none."""
    if not centers:
        return 0.0
    crops = np.stack([getCtRawCandidate(uid, xyz, CLASSIFIER_CROP_IRC)[0] for xyz in centers])
    with torch.inference_mode():
        _, probs = model(torch.from_numpy(crops).float().unsqueeze(1).to(device))
    return float(probs[:, 1].max())


def found_by_run(run_dir: Path, nodules: list, device: torch.device) -> list[bool]:
    """Which nodules a run finds at its recorded threshold, checked against the recorded count."""
    recorded = json.loads((run_dir / "eval_val.json").read_text(encoding="utf-8"))
    threshold = recorded["chosen_threshold"]["value"]
    model = loadClassifier(run_dir / "checkpoints" / "best.pt", device)
    flags = [
        best_score(model, uid, matching_centers(uid, center, diameter), device) > threshold
        for uid, _, center, diameter in nodules
    ]
    expected = recorded["at_chosen_threshold"]["nodules"]["found"]
    if sum(flags) != expected:
        raise ValueError(f"{run_dir.name}: recomputed {sum(flags)} found nodules, recorded {expected}")
    return flags


def split_uids(split: str) -> list[str]:
    """Sorted scans of a split."""
    if split == "val":
        return getSegSeriesList(val_stride=10, isValSet_bool=True)
    return sorted(uid for uid, subset in getSeriesSubsetMap().items() if subset == "subset9")


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``nodules_<split>.webp`` and ``nodules_<split>.json``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--classifier-group", type=Path, help="Act II runs; validation only")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "presentation" / "assets" / "story")
    args = parser.parse_args(argv)

    uids = split_uids(args.split)
    nodules = split_nodules(uids)

    tiles, rows = [], []
    for uid, ordinal, center, diameter in nodules:
        ct = getCt(uid)
        irc = xyz2irc(center, ct.origin_xyz, ct.vxSize_xyz, ct.direction_a)
        tiles.append(tile_around(ct.hu_a, irc))
        rows.append({"scan_ordinal": ordinal, "diameter_mm": diameter, "mm_per_px": float(ct.vxSize_xyz[0])})

    runs = {}
    if args.split == "val" and args.classifier_group:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for run_dir in sorted(p.parent for p in args.classifier_group.glob("*/eval_val.json")):
            runs[run_dir.name] = found_by_run(run_dir, nodules, device)

    args.out.mkdir(parents=True, exist_ok=True)
    save_webp(args.out / f"nodules_{args.split}.webp", tile_atlas(window8(np.stack(tiles), -1000, 400), COLUMNS), 88)
    payload = {
        "schema_version": 1,
        "created_utc": utc_now_iso(),
        "git": get_git_info(),
        "split": args.split,
        "scans": len(uids),
        "tile": TILE,
        "columns": COLUMNS,
        "hu_window": [-1000, 400],
        "nodules": rows,
        "found_by_run": runs,
    }
    write_json_atomic(args.out / f"nodules_{args.split}.json", payload)
    print({"nodules": len(rows), **{name: sum(flags) for name, flags in runs.items()}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
