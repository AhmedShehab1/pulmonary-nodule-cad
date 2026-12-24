#!/usr/bin/env python3
"""One small real slice per scan, for the archive hall (`presentation/assets/story/film/`).

``archive.webp`` holds a tile for each of the dataset's scans and ``archive.json`` says which
part each scan plays: ``train``, ``val``, ``test`` or ``unused``. Scans that are not on disk
(subsets 6-8, which the project never used) get an empty tile. Scans are numbered inside their
group; no ``series_uid`` is written.

Only the middle slice of each ``.raw`` file is read, so hundreds of scans take seconds.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
from export_story_volume import REPO_ROOT, save_webp, tile_atlas, window8

from pulmonary_cad.utils.provenance import get_git_info, utc_now_iso, write_json_atomic

TILE = 48
COLUMNS = 37
VAL_STRIDE = 10
GROUP_ORDER = ("train", "val", "test", "unused")


def read_header(path: Path) -> dict[str, str]:
    """Key-value pairs of a MetaImage header."""
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    return {key.strip(): value.strip() for key, value in pairs}


def middle_slice(mhd_path: Path) -> np.ndarray:
    """The middle axial slice in Hounsfield units, read straight from the raw file."""
    header = read_header(mhd_path)
    cols, rows, slices = (int(v) for v in header["DimSize"].split())
    if header["ElementType"] != "MET_SHORT":
        raise ValueError(f"unexpected voxel type {header['ElementType']}")
    raw_path = mhd_path.with_name(header["ElementDataFile"])
    offset = (slices // 2) * rows * cols * 2
    return np.fromfile(raw_path, dtype="<i2", count=rows * cols, offset=offset).reshape(rows, cols)


def shrink(slice_a: np.ndarray, size: int = TILE) -> np.ndarray:
    """Average blocks down to ``size`` x ``size`` after windowing."""
    step = slice_a.shape[0] // size
    trimmed = np.clip(slice_a[: step * size, : step * size], -1000, 400).astype(np.float32)
    return window8(trimmed.reshape(size, step, size, step).mean(axis=(1, 3)), -1000, 400)


def group_scans(paths: dict[str, Path], all_uids: Sequence[str]) -> dict[str, list[str]]:
    """The project's own split: every tenth scan of the training subsets is validation."""
    held_out = sorted(uid for uid, path in paths.items() if path.parent.name == "subset9")
    study = sorted(uid for uid, path in paths.items() if path.parent.name != "subset9")
    val = study[::VAL_STRIDE]
    return {
        "train": [uid for uid in study if uid not in set(val)],
        "val": val,
        "test": held_out,
        "unused": sorted(set(all_uids) - set(paths)),
    }


def find_scans(folders: Sequence[Path], candidates_csv: Path) -> tuple[dict[str, Path], list[str]]:
    """Headers of the scans on disk by identifier, and every identifier of the dataset."""
    paths = {path.stem: path for folder in folders for path in folder.glob("subset*/*.mhd")}
    with open(candidates_csv, newline="") as csv_file:
        all_uids = sorted({row["seriesuid"] for row in csv.DictReader(csv_file)})
    return paths, all_uids


def main(argv: Sequence[str] | None = None) -> int:
    """Read every scan found under ``--data-dirs`` and write the atlas."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--candidates", type=Path, required=True, help="candidates_V2.csv, for the full list of scans")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "presentation" / "assets" / "story" / "film")
    args = parser.parse_args(argv)

    paths, all_uids = find_scans(args.data_dirs, args.candidates)
    groups = group_scans(paths, all_uids)
    order = [(name, uid) for name in GROUP_ORDER for uid in groups[name]]
    empty = np.zeros((TILE, TILE), dtype=np.uint8)
    tiles = [shrink(middle_slice(paths[uid])) if uid in paths else empty for _, uid in order]

    args.out.mkdir(parents=True, exist_ok=True)
    save_webp(args.out / "archive.webp", tile_atlas(np.stack(tiles), COLUMNS), 80)
    payload = {
        "schema_version": 1,
        "created_utc": utc_now_iso(),
        "git": get_git_info(),
        "tile": TILE,
        "columns": COLUMNS,
        "counts": dict(Counter(name for name, _ in order)),
        "groups": [name for name, _ in order],
    }
    write_json_atomic(args.out / "archive.json", payload)
    print(payload["counts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
