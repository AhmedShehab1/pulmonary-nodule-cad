"""Pre-registered validation-split protagonist selection over LUNA16 V2 metadata."""

from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from pulmonary_cad.config import get_candidates_csv_filename
from pulmonary_cad.data.datasets import (
    CandidateInfoTuple,
    _load_candidate_info_list,
    _split_by_series,
)

DEFAULT_VAL_STRIDE = 10

AnnotationTuple = tuple[str, tuple[float, float, float], float]


@dataclass(frozen=True)
class ProtagonistSelection:
    """Deterministic pre-registered protagonist nodule and split statistics."""

    series_uid: str
    diameter_mm: float
    target_median_diameter_mm: float
    annotation_xyz: tuple[float, float, float]
    matched_candidate_xyz: tuple[float, float, float]
    matched_positive_count: int
    total_series_count: int
    val_series_count: int
    total_annotations_count: int


def _read_annotations(annotations_path: Path) -> list[AnnotationTuple]:
    """Load all rows from ``annotations.csv`` as ``(series_uid, xyz, diameter_mm)`` tuples."""
    if not annotations_path.is_file():
        raise FileNotFoundError(f"annotations.csv not found at {annotations_path}")
    records: list[AnnotationTuple] = []
    with open(annotations_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            records.append(
                (row[0], (float(row[1]), float(row[2]), float(row[3])), float(row[4]))
            )
    if not records:
        raise ValueError(f"No annotation rows found in {annotations_path}")
    return records


def _first_matching_annotation(
    cand_xyz: tuple[float, float, float],
    series_annotations: Sequence[AnnotationTuple],
) -> AnnotationTuple | None:
    """Return the first annotation in CSV order satisfying ``|delta| <= diameter / 4`` per axis."""
    for annotation in series_annotations:
        ann_xyz, limit = annotation[1], annotation[2] / 4.0
        if all(abs(cand_xyz[axis] - ann_xyz[axis]) <= limit for axis in range(3)):
            return annotation
    return None


def _match_validation_positives(
    annotations: Sequence[AnnotationTuple],
    val_candidates: Sequence[CandidateInfoTuple],
) -> dict[AnnotationTuple, list[tuple[float, float, float]]]:
    """Map validation annotations to all matching ``class == 1`` V2 candidates."""
    by_series: dict[str, list[AnnotationTuple]] = defaultdict(list)
    for ann in annotations:
        by_series[ann[0]].append(ann)

    matched: dict[AnnotationTuple, list[tuple[float, float, float]]] = defaultdict(list)
    for cand in val_candidates:
        if not cand.isNodule_bool:
            continue
        hit = _first_matching_annotation(cand.center_xyz, by_series.get(cand.series_uid, ()))
        if hit is not None:
            matched[hit].append(cand.center_xyz)
    return matched


def _choose_winning_annotation(
    annotations: Sequence[AnnotationTuple],
    val_series_set: set[str],
    matched_by_ann: dict[AnnotationTuple, list[tuple[float, float, float]]],
    target_median: float,
) -> AnnotationTuple:
    """Choose the eligible validation annotation closest to ``target_median`` with tie-breakers."""
    eligible = [
        ann for ann in annotations if ann[0] in val_series_set and matched_by_ann.get(ann)
    ]
    if not eligible:
        raise ValueError("No validation-split annotation matched a class==1 candidate.")
    return min(
        eligible,
        key=lambda ann: (abs(ann[2] - target_median), ann[0], ann[1]),
    )


def _pick_canonical_candidate(
    matched_coords: Sequence[tuple[float, float, float]],
    ann_xyz: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Pick the matched positive candidate closest to ``ann_xyz`` (ties: lowest XYZ)."""
    best_xyz = matched_coords[0]
    best_key = (sum((best_xyz[i] - ann_xyz[i]) ** 2 for i in range(3)), best_xyz)
    for xyz in matched_coords[1:]:
        key = (sum((xyz[i] - ann_xyz[i]) ** 2 for i in range(3)), xyz)
        if key < best_key:
            best_key = key
            best_xyz = xyz
    return best_xyz


def select_protagonist(
    data_dir: Path,
    candidates_filename: str | None = None,
    val_stride: int = DEFAULT_VAL_STRIDE,
) -> tuple[ProtagonistSelection, list[CandidateInfoTuple]]:
    """Select the pre-registered protagonist nodule and return all its scan candidates."""
    csv_name = candidates_filename or get_candidates_csv_filename()
    candidates_path = data_dir / csv_name
    if not candidates_path.is_file():
        raise FileNotFoundError(f"{csv_name} not found at {candidates_path}")

    annotations = _read_annotations(data_dir / "annotations.csv")
    target_median = float(statistics.median(ann[2] for ann in annotations))

    _load_candidate_info_list.cache_clear()
    all_candidates = _load_candidate_info_list(False, str(data_dir), csv_name)
    val_candidates = _split_by_series(all_candidates, val_stride, is_val=True)

    val_series_set = {c.series_uid for c in val_candidates}
    matched_by_ann = _match_validation_positives(annotations, val_candidates)
    winner = _choose_winning_annotation(annotations, val_series_set, matched_by_ann, target_median)
    matched_coords = matched_by_ann[winner]
    canonical_xyz = _pick_canonical_candidate(matched_coords, winner[1])

    selection = ProtagonistSelection(
        series_uid=winner[0],
        diameter_mm=winner[2],
        target_median_diameter_mm=target_median,
        annotation_xyz=winner[1],
        matched_candidate_xyz=canonical_xyz,
        matched_positive_count=len(matched_coords),
        total_series_count=len({c.series_uid for c in all_candidates}),
        val_series_count=len(val_series_set),
        total_annotations_count=len(annotations),
    )
    scan_candidates = [c for c in val_candidates if c.series_uid == winner[0]]
    return selection, scan_candidates
