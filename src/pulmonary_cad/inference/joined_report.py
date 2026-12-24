"""De-identified JSON report for the joined system (U-Net candidates + classifier).

Every scan is described by a :class:`ScanResult`: its U-Net candidates, the annotated
nodules and the classifier views ``(candidates, classifiers, flips)`` from
``scoreCandidatesAllViews``. Scans are numbered by their position in the sorted scan list
(``scan_ordinal``), so no ``series_uid`` ever reaches the report.

Hit rule (LUNA16): a candidate within a nodule's radius hits it; a candidate hitting no
nodule is a false alarm. A candidate counts as a detection when its score is strictly above
the threshold, the same convention as the classifier's own evaluation.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np

from pulmonary_cad.data.masks import AnnotationTuple
from pulmonary_cad.inference.froc import _hitMatrix, _scanScores, computeFroc
from pulmonary_cad.inference.seg_candidates import SegCandidateTuple

__all__ = [
    "MAX_FP_PER_SCAN",
    "THRESHOLD_RULE_TEXT",
    "VARIANTS",
    "ScanResult",
    "buildJoinedReport",
    "chooseThreshold",
    "selectVariant",
]

MAX_FP_PER_SCAN = 4.0
THRESHOLD_RULE_TEXT = (
    "Lowest threshold on validation keeping false alarms <= floor(4 * n_val_scans), "
    "applied unchanged to the held-out test set."
)

# Ways to turn a scan's (candidates, classifiers, flips) views into one score per candidate.
VARIANTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "best_classifier": lambda views: views[:, 0, 0],
    "best_classifier_flips": lambda views: views[:, 0, :].mean(axis=1),
    "top3_classifiers": lambda views: views[:, :, 0].mean(axis=1),
    "top3_classifiers_flips": lambda views: views.mean(axis=(1, 2)),
}


class ScanResult(NamedTuple):
    """Everything the report needs about one scan."""

    candidates: Sequence[SegCandidateTuple]
    views: np.ndarray  # (candidates, classifiers, flips)
    annotations: Sequence[AnnotationTuple]


def chooseThreshold(false_scores: np.ndarray, n_scans: int, max_fp_per_scan: float = MAX_FP_PER_SCAN) -> float:
    """Lowest threshold with at most ``floor(max_fp_per_scan * n_scans)`` false scores above it."""
    if n_scans <= 0:
        raise ValueError(f"n_scans must be positive, got {n_scans}")
    allowed = math.floor(max_fp_per_scan * n_scans)
    if allowed >= len(false_scores):
        return 0.0
    return float(np.sort(false_scores)[::-1][allowed])


def _variantScores(scans: Sequence[ScanResult], variant: str) -> list[np.ndarray]:
    return [VARIANTS[variant](scan.views) for scan in scans]


def _splitScores(scans: Sequence[ScanResult], scores: Sequence[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """All false-alarm scores pooled, and each scan's best score per nodule (-inf if never hit)."""
    parts = [_scanScores(scan.candidates, s, scan.annotations) for scan, s in zip(scans, scores)]
    return np.concatenate([false for false, _ in parts]), [best for _, best in parts]


def _operatingPoint(false_scores: np.ndarray, nodule_best: np.ndarray, n_scans: int, threshold: float) -> dict[str, Any]:
    found = int((nodule_best > threshold).sum())
    fp = int((false_scores > threshold).sum())
    return {
        "threshold": threshold,
        "nodules": {"found": found, "total": len(nodule_best), "recall": _ratio(found, len(nodule_best))},
        "false_alarms": fp,
        "fp_per_scan": _ratio(fp, n_scans),
    }


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _froc(scans: Sequence[ScanResult], scores: Sequence[np.ndarray]) -> dict[str, Any]:
    keys = [str(i) for i in range(len(scans))]
    result = computeFroc(
        {k: scan.candidates for k, scan in zip(keys, scans)},
        dict(zip(keys, scores)),
        {k: scan.annotations for k, scan in zip(keys, scans)},
    )
    points = [
        {"fp_per_scan": rate, "sensitivity": sens}
        for rate, sens in zip(result.fp_rates, result.sensitivities)
    ]
    return {"cpm": result.cpm, "points": points}


def _variantReport(scans: Sequence[ScanResult], variant: str, threshold: float | None) -> dict[str, Any]:
    scores = _variantScores(scans, variant)
    false_scores, best = _splitScores(scans, scores)
    if threshold is None:
        threshold = chooseThreshold(false_scores, len(scans))
    return {
        "at_threshold": _operatingPoint(false_scores, np.concatenate(best), len(scans), threshold),
        "froc": _froc(scans, scores),
    }


def selectVariant(variants: Mapping[str, Mapping[str, Any]]) -> str:
    """Highest validation CPM; ties go to the simpler setup (earlier in ``VARIANTS``)."""
    order = list(VARIANTS)
    return min(variants, key=lambda name: (-variants[name]["froc"]["cpm"], order.index(name)))


def _unetReport(scans: Sequence[ScanResult]) -> dict[str, Any]:
    """What the U-Net alone proposes, before any classifier."""
    zeros = [np.zeros(len(scan.candidates)) for scan in scans]
    false_scores, best = _splitScores(scans, zeros)
    point = _operatingPoint(false_scores, np.concatenate(best), len(scans), -1.0)
    del point["threshold"]
    return {**point, "candidates": sum(len(scan.candidates) for scan in scans)}


def _noduleRows(scans: Sequence[ScanResult], scores: Sequence[np.ndarray], threshold: float) -> list[dict[str, Any]]:
    _, best = _splitScores(scans, scores)
    rows = []
    for ordinal, (scan, nodule_best) in enumerate(zip(scans, best)):
        for ann, score in zip(scan.annotations, nodule_best):
            seen = bool(np.isfinite(score))
            rows.append(
                {
                    "scan_ordinal": ordinal,
                    "center_xyz_mm": list(ann.center_xyz),
                    "diameter_mm": ann.diameter_mm,
                    "unet_found": seen,
                    "max_score": float(score) if seen else None,
                    "found": bool(score > threshold),
                }
            )
    return rows


def _failureCase(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Pre-registered: the largest missed nodule; ties by scan ordinal, then centre."""
    missed = [row for row in rows if not row["found"]]
    if not missed:
        return None
    worst = min(missed, key=lambda r: (-r["diameter_mm"], r["scan_ordinal"], r["center_xyz_mm"]))
    return {"selection_rule": "largest_missed_nodule", **worst}


def _scanDetail(scan: ScanResult, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    """Every candidate of one scan, for the story deck."""
    hits = _hitMatrix(scan.candidates, scan.annotations).any(axis=0)
    fields = ["x_mm", "y_mm", "z_mm", "voxels", "unet_prob", "score", "hits_nodule"]
    rows = [
        [*(round(float(v), 3) for v in cand.center_xyz), cand.voxel_count, cand.max_prob, float(score), bool(hit)]
        for cand, score, hit in zip(scan.candidates, scores, hits)
    ]
    kept = scores > threshold
    return {
        "candidates_total": len(rows),
        "kept": int(kept.sum()),
        "false_alarms": int((kept & ~hits).sum()),
        "fields": fields,
        "candidates": rows,
    }


def buildJoinedReport(
    scans: Sequence[ScanResult],
    frozen: tuple[str, Mapping[str, float]] | None = None,
    protagonist_ordinal: int | None = None,
) -> dict[str, Any]:
    """Report for one split.

    ``frozen`` is ``None`` on validation, where each variant's threshold and the variant are
    chosen; on the test split it is ``(variant, {variant: threshold})`` from validation.
    """
    thresholds = frozen[1] if frozen else {}
    variants = {name: _variantReport(scans, name, thresholds.get(name)) for name in VARIANTS}
    selected = frozen[0] if frozen else selectVariant(variants)
    threshold = variants[selected]["at_threshold"]["threshold"]
    scores = _variantScores(scans, selected)
    rows = _noduleRows(scans, scores, threshold)
    report = {
        "scans": len(scans),
        "unet_only": _unetReport(scans),
        "variants": variants,
        "selected_variant": selected,
        "headline": variants[selected]["at_threshold"],
        "nodules": rows,
        "failure_case": _failureCase(rows),
    }
    if protagonist_ordinal is not None:
        detail = _scanDetail(scans[protagonist_ordinal], scores[protagonist_ordinal], threshold)
        nodules = [row for row in rows if row["scan_ordinal"] == protagonist_ordinal]
        report["protagonist_scan"] = {**detail, "nodules": nodules}
    return report
