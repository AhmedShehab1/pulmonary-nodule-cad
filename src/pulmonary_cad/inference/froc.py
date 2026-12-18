"""Official LUNA16 score for the joined system: FROC sensitivities and CPM (task S6).

LUNA16 ranks systems by the CPM: the average share of nodules found at 7 false-alarm
levels, 1/8, 1/4, 1/2, 1, 2, 4 and 8 false candidates per scan. For each level the
threshold is lowered as far as the false-alarm budget allows, and the nodules with a
candidate scoring above it count as found.

Same hit rule as ``seg_evaluation``: a candidate inside a nodule's radius hits it; a
nodule's score is its best hitting candidate; a candidate hitting no nodule is false.
A nodule with no hitting candidate at all can never be found.
"""

from __future__ import annotations

import math
from typing import Mapping, NamedTuple, Sequence

import numpy as np

from pulmonary_cad.data.masks import AnnotationTuple
from pulmonary_cad.inference.seg_candidates import SegCandidateTuple
from pulmonary_cad.inference.seg_evaluation import _centersArray

__all__ = ["FROC_FP_RATES", "FrocResult", "computeFroc", "formatFroc"]

FROC_FP_RATES: tuple[float, ...] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


class FrocResult(NamedTuple):
    """Share of nodules found at each false-alarm level, and their average (CPM)."""

    fp_rates: tuple[float, ...]
    sensitivities: tuple[float, ...]
    cpm: float


def _hitMatrix(candidates: Sequence[SegCandidateTuple], annotations: Sequence[AnnotationTuple]) -> np.ndarray:
    """``(nodules, candidates)``: True where a candidate lies within the nodule's radius."""
    cand_a = _centersArray([cand.center_xyz for cand in candidates])
    nodule_a = _centersArray([ann.center_xyz for ann in annotations])
    radii_a = np.asarray([ann.diameter_mm / 2.0 for ann in annotations], dtype=np.float64)
    distances_a = np.linalg.norm(nodule_a[:, None, :] - cand_a[None, :, :], axis=2)
    return distances_a <= radii_a[:, None]


def _scanScores(
    candidates: Sequence[SegCandidateTuple],
    scores: np.ndarray,
    annotations: Sequence[AnnotationTuple],
) -> tuple[np.ndarray, np.ndarray]:
    """For one scan: scores of the false candidates, and each nodule's best score (-inf if none)."""
    scores_a = np.asarray(scores, dtype=np.float64)
    if len(candidates) != len(scores_a):
        raise ValueError(f"{len(candidates)} candidates but {len(scores_a)} scores")
    hits_a = _hitMatrix(candidates, annotations)
    false_scores = scores_a[~hits_a.any(axis=0)]
    nodule_best = np.where(hits_a, scores_a[None, :], -np.inf).max(axis=1, initial=-np.inf)
    return false_scores, nodule_best


def _sensitivityAtBudget(false_desc: np.ndarray, nodule_best: np.ndarray, allowed_fp: int) -> float:
    """Share of nodules found at the lowest threshold that keeps at most ``allowed_fp`` false candidates."""
    if allowed_fp >= len(false_desc):
        return float(np.isfinite(nodule_best).mean())
    # The threshold must lie above the (allowed_fp + 1)-th highest false score.
    return float((nodule_best > false_desc[allowed_fp]).mean())


def computeFroc(
    candidates_by_uid: Mapping[str, Sequence[SegCandidateTuple]],
    scores_by_uid: Mapping[str, np.ndarray],
    annotations_by_uid: Mapping[str, Sequence[AnnotationTuple]],
) -> FrocResult:
    """FROC and CPM over every scan in ``candidates_by_uid`` (list every evaluated scan)."""
    false_parts, nodule_parts = [], []
    for series_uid, candidates in candidates_by_uid.items():
        false_scores, nodule_best = _scanScores(
            candidates, scores_by_uid[series_uid], annotations_by_uid.get(series_uid, [])
        )
        false_parts.append(false_scores)
        nodule_parts.append(nodule_best)

    nodule_best = np.concatenate(nodule_parts) if nodule_parts else np.zeros(0)
    if len(nodule_best) == 0:
        nan_rates = tuple(math.nan for _ in FROC_FP_RATES)
        return FrocResult(FROC_FP_RATES, nan_rates, math.nan)

    false_desc = np.sort(np.concatenate(false_parts))[::-1]
    scan_count = len(candidates_by_uid)
    sensitivities = tuple(
        _sensitivityAtBudget(false_desc, nodule_best, math.floor(rate * scan_count)) for rate in FROC_FP_RATES
    )
    return FrocResult(FROC_FP_RATES, sensitivities, float(np.mean(sensitivities)))


def formatFroc(result: FrocResult, label: str) -> str:
    """One line: the 7 sensitivities and the CPM."""
    parts = "  ".join(f"{rate:g}: {sens:.3f}" for rate, sens in zip(result.fp_rates, result.sensitivities))
    return f"{label}: CPM {result.cpm:.3f}  |  found at false alarms per scan  {parts}"
