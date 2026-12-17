"""Score segmentation candidates against the real nodules (task S5 check, reused in S6).

LUNA16 rule: a nodule is **found** when at least one candidate centre lies within its
radius (distance in mm <= diameter / 2). A candidate that lies within the radius of no
nodule is a **false candidate**. Extra candidates on an already found nodule are neither
found twice nor counted as false.

Two numbers come out, summed over scans: recall per nodule (found / nodules) and false
candidates per scan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from pulmonary_cad.data.masks import AnnotationTuple
from pulmonary_cad.inference.seg_candidates import SegCandidateTuple

__all__ = [
    "DetectionCounts",
    "evaluateCandidates",
    "formatDetectionLine",
    "matchScanCandidates",
]


@dataclass(frozen=True)
class DetectionCounts:
    """Counts for one or more scans; add two with ``+`` to sum over scans."""

    scans: int = 0
    nodules: int = 0
    found: int = 0
    false_candidates: int = 0

    def __add__(self, other: DetectionCounts) -> DetectionCounts:
        return DetectionCounts(
            self.scans + other.scans,
            self.nodules + other.nodules,
            self.found + other.found,
            self.false_candidates + other.false_candidates,
        )

    @property
    def recall(self) -> float:
        """Share of real nodules found; NaN when there are no nodules."""
        if self.nodules == 0:
            return math.nan
        return self.found / self.nodules

    @property
    def false_per_scan(self) -> float:
        """Average number of false candidates per scan; NaN when there are no scans."""
        if self.scans == 0:
            return math.nan
        return self.false_candidates / self.scans


def _centersArray(centers: Sequence[Sequence[float]]) -> np.ndarray:
    """``(N, 3)`` float array of XYZ centres; ``(0, 3)`` when empty."""
    return np.asarray(centers, dtype=np.float64).reshape(-1, 3)


def matchScanCandidates(
    candidates: Sequence[SegCandidateTuple],
    annotations: Sequence[AnnotationTuple],
) -> DetectionCounts:
    """Count found nodules and false candidates for one scan (all centres in mm)."""
    cand_a = _centersArray([cand.center_xyz for cand in candidates])
    nodule_a = _centersArray([ann.center_xyz for ann in annotations])
    radii_a = np.asarray([ann.diameter_mm / 2.0 for ann in annotations], dtype=np.float64)

    distances_a = np.linalg.norm(nodule_a[:, None, :] - cand_a[None, :, :], axis=2)
    hits_a = distances_a <= radii_a[:, None]  # (nodules, candidates)

    return DetectionCounts(
        scans=1,
        nodules=len(annotations),
        found=int(hits_a.any(axis=1).sum()),
        false_candidates=int((~hits_a.any(axis=0)).sum()),
    )


def evaluateCandidates(
    candidates_by_uid: Mapping[str, Sequence[SegCandidateTuple]],
    annotations_by_uid: Mapping[str, Sequence[AnnotationTuple]],
) -> DetectionCounts:
    """Sum ``matchScanCandidates`` over every scan in ``candidates_by_uid``.

    A scan with no entry in ``annotations_by_uid`` has no nodules, so all its
    candidates are false. List every evaluated scan, even one with no candidates.
    """
    total = DetectionCounts()
    for series_uid, candidates in candidates_by_uid.items():
        total = total + matchScanCandidates(candidates, annotations_by_uid.get(series_uid, []))
    return total


def formatDetectionLine(counts: DetectionCounts, label: str) -> str:
    """One readable line, e.g. ``threshold 0.5: found 45/50 nodules (recall 0.900), ...``."""
    return (
        f"{label}: found {counts.found}/{counts.nodules} nodules (recall {counts.recall:.3f}), "
        f"{counts.false_per_scan:.1f} false candidates per scan ({counts.scans} scans)"
    )
