"""Pure CPU classifier evaluation: FROC, per-nodule recall, failure case, protagonist."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from pulmonary_cad.data.datasets import CandidateInfoTuple, HELDOUT_TEST_SUBSETS
from pulmonary_cad.training.metrics import _compute_roc_auc
from pulmonary_cad.utils.provenance import utc_now_iso

FROC_FP_PER_SCAN: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)
THRESHOLD_RULE_MAX_FP_PER_SCAN: float = 4.0
THRESHOLD_RULE_TEXT: str = (
    "Lowest threshold on validation keeping false positives <= floor(4 * n_val_scans) "
    "(best recall at <= 4 FP/scan), applied unchanged to the held-out test set."
)


@dataclass(frozen=True)
class ProtagonistSpec:
    """Reference Act I protagonist scan UID and target annotation center."""

    series_uid: str
    annotation_xyz_mm: tuple[float, float, float]


@dataclass(frozen=True)
class EvaluationInputs:
    """Aligned candidates, scores, annotations, and sorted scan UIDs for one split."""

    candidates: Sequence[CandidateInfoTuple]
    scores: np.ndarray
    annotations: Mapping[str, Sequence[tuple[tuple[float, float, float], float]]]
    scan_uids: tuple[str, ...]
    protagonist: ProtagonistSpec | None = None


@dataclass(frozen=True)
class NoduleMatch:
    """One ground-truth annotated nodule and its matching positive candidate indices."""

    scan_ordinal: int
    series_uid: str
    center_xyz_mm: tuple[float, float, float]
    diameter_mm: float
    candidate_indices: tuple[int, ...]


@dataclass(frozen=True)
class ReportMetadata:
    """Provenance and checkpoint metadata attached to an evaluation report."""

    split: str
    final_test: bool
    git_info: dict[str, Any]
    checkpoint: dict[str, Any]
    data_info: dict[str, Any]


def _safe_div(numerator: float, denominator: float) -> float | None:
    """Return ``numerator / denominator`` or ``None`` when ``denominator == 0``."""
    if denominator == 0:
        return None
    return float(numerator / denominator)


def _matches_box(
    cand_xyz: tuple[float, float, float],
    ann_xyz: tuple[float, float, float],
    diameter_mm: float,
) -> bool:
    """Return True when ``cand_xyz`` falls within ``diameter_mm / 4`` per axis."""
    limit = diameter_mm / 4.0
    return all(abs(cand_xyz[i] - ann_xyz[i]) <= limit for i in range(3))


def _match_series_annotations(
    candidates: Sequence[CandidateInfoTuple],
    series_pos: Sequence[int],
    series_annotations: Sequence[tuple[tuple[float, float, float], float]],
    scan_info: tuple[int, str],
) -> list[NoduleMatch]:
    """Match all annotated nodules of one scan to its positive candidate indices."""
    scan_ordinal, uid = scan_info
    matches: list[NoduleMatch] = []
    for ann_xyz, diameter_mm in series_annotations:
        matched = tuple(
            idx
            for idx in series_pos
            if _matches_box(candidates[idx].center_xyz, ann_xyz, diameter_mm)
        )
        matches.append(
            NoduleMatch(
                scan_ordinal=scan_ordinal,
                series_uid=uid,
                center_xyz_mm=(
                    float(ann_xyz[0]),
                    float(ann_xyz[1]),
                    float(ann_xyz[2]),
                ),
                diameter_mm=float(diameter_mm),
                candidate_indices=matched,
            )
        )
    return matches


def match_nodules(
    candidates: Sequence[CandidateInfoTuple],
    annotations: Mapping[str, Sequence[tuple[tuple[float, float, float], float]]],
    scan_uids: Sequence[str],
) -> list[NoduleMatch]:
    """Match each scan's annotated nodules to positive candidates under ``|Δ| <= d/4``."""
    pos_by_series: dict[str, list[int]] = {}
    for idx, cand in enumerate(candidates):
        if cand.isNodule_bool:
            pos_by_series.setdefault(cand.series_uid, []).append(idx)

    matches: list[NoduleMatch] = []
    for scan_ordinal, uid in enumerate(sorted(scan_uids)):
        matches.extend(
            _match_series_annotations(
                candidates,
                pos_by_series.get(uid, ()),
                annotations.get(uid, ()),
                (scan_ordinal, uid),
            )
        )
    return matches


def confusion_at(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, int]:
    """Compute TP, FP, TN, FN using strict inequality ``score > threshold``."""
    pos_true = labels.astype(bool)
    pos_pred = scores > threshold
    tp = int(np.sum(pos_true & pos_pred))
    fp = int(np.sum((~pos_true) & pos_pred))
    tn = int(np.sum((~pos_true) & (~pos_pred)))
    fn = int(np.sum(pos_true & (~pos_pred)))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def threshold_for_fp_budget(
    neg_scores: np.ndarray,
    n_scans: int,
    fp_per_scan: float,
) -> float:
    """Return the lowest threshold achieving at most ``floor(fp_per_scan * n_scans)`` FPs.

    With strict ``score > threshold`` predictions, picking the ``(k + 1)``-th largest
    negative score (index ``k`` in descending order) guarantees ``FP <= k`` even when
    negative scores contain ties.
    """
    if n_scans <= 0:
        raise ValueError(f"n_scans must be positive, got {n_scans}")
    budget = math.floor(fp_per_scan * n_scans)
    if budget < 0:
        raise ValueError(f"fp_per_scan must be non-negative, got {fp_per_scan}")
    if len(neg_scores) == 0 or budget >= len(neg_scores):
        return 0.0
    sorted_desc = np.sort(neg_scores)[::-1]
    return float(sorted_desc[budget])


def _nodule_max_score(match: NoduleMatch, scores: np.ndarray) -> float | None:
    """Return the highest predicted score among candidates matching a nodule."""
    if not match.candidate_indices:
        return None
    return float(max(scores[idx] for idx in match.candidate_indices))


def _count_found_nodules(
    nodule_matches: Sequence[NoduleMatch],
    scores: np.ndarray,
    threshold: float,
) -> tuple[int, int, int]:
    """Return ``(found, total, v2_ceiling)`` nodule counts at ``threshold``."""
    found = 0
    v2_ceiling = 0
    for match in nodule_matches:
        max_score = _nodule_max_score(match, scores)
        if max_score is None:
            continue
        v2_ceiling += 1
        if max_score > threshold:
            found += 1
    return found, len(nodule_matches), v2_ceiling


def operating_point(
    inputs: EvaluationInputs,
    nodule_matches: Sequence[NoduleMatch],
    threshold: float,
) -> dict[str, Any]:
    """Compute candidate- and nodule-level metrics at a single decision threshold."""
    labels = np.array([c.isNodule_bool for c in inputs.candidates], dtype=np.int64)
    conf = confusion_at(labels, inputs.scores, threshold)
    tp, fp, tn, fn = conf["tp"], conf["fp"], conf["tn"], conf["fn"]
    pos_total = tp + fn
    n_scans = len(inputs.scan_uids)

    cand_recall = _safe_div(tp, pos_total)
    precision = _safe_div(tp, tp + fp)
    f1 = None if pos_total == 0 else _safe_div(2 * tp, 2 * tp + fp + fn)
    acc_pct = _safe_div(100.0 * (tp + tn), tp + tn + fp + fn)

    found, total_nodules, v2_ceiling = _count_found_nodules(
        nodule_matches, inputs.scores, threshold
    )
    return {
        "threshold": float(threshold),
        "confusion": conf,
        "candidate_recall": cand_recall,
        "precision": precision,
        "f1": f1,
        "fp_per_scan": float(fp / n_scans),
        "nodules": {
            "found": found,
            "total": total_nodules,
            "v2_ceiling": v2_ceiling,
            "recall": _safe_div(found, total_nodules),
            "recall_within_ceiling": _safe_div(found, v2_ceiling),
        },
        "accuracy_trap_context": {
            "accuracy_pct": acc_pct,
            "candidate_recall": cand_recall,
        },
    }


def froc(
    inputs: EvaluationInputs,
    nodule_matches: Sequence[NoduleMatch],
    fp_points: Sequence[float] = FROC_FP_PER_SCAN,
) -> list[dict[str, Any]]:
    """Evaluate FROC operating points across target FP/scan budgets."""
    labels = np.array([c.isNodule_bool for c in inputs.candidates], dtype=np.int64)
    neg_scores = inputs.scores[labels == 0]
    n_scans = len(inputs.scan_uids)
    points: list[dict[str, Any]] = []

    for target_fp in fp_points:
        threshold = threshold_for_fp_budget(neg_scores, n_scans, float(target_fp))
        conf = confusion_at(labels, inputs.scores, threshold)
        found, total_nodules, _ = _count_found_nodules(
            nodule_matches, inputs.scores, threshold
        )
        points.append(
            {
                "target_fp_per_scan": float(target_fp),
                "threshold": float(threshold),
                "fp": int(conf["fp"]),
                "fp_per_scan": float(conf["fp"] / n_scans),
                "candidate_recall": _safe_div(conf["tp"], conf["tp"] + conf["fn"]),
                "nodules_found": int(found),
                "nodule_recall": _safe_div(found, total_nodules),
            }
        )
    return points


def choose_threshold(
    froc_points: Sequence[dict[str, Any]],
    target_fp: float = THRESHOLD_RULE_MAX_FP_PER_SCAN,
) -> float:
    """Return the FROC threshold corresponding to ``target_fp`` FP/scan."""
    for point in froc_points:
        if math.isclose(float(point["target_fp_per_scan"]), target_fp, abs_tol=1e-9):
            return float(point["threshold"])
    raise ValueError(
        f"Target FP/scan {target_fp} not found in FROC points: "
        f"{[p['target_fp_per_scan'] for p in froc_points]}"
    )


def _missed_nodule_failure(
    nodule_matches: Sequence[NoduleMatch],
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any] | None:
    """Select the largest missed nodule within the V2 ceiling per STORY §9."""
    missed: list[tuple[tuple[float, int, float, float, float], NoduleMatch, float]] = []
    for match in nodule_matches:
        max_score = _nodule_max_score(match, scores)
        if max_score is None or max_score > threshold:
            continue
        sort_key = (
            -match.diameter_mm,
            match.scan_ordinal,
            match.center_xyz_mm[0],
            match.center_xyz_mm[1],
            match.center_xyz_mm[2],
        )
        missed.append((sort_key, match, max_score))

    if not missed:
        return None
    _, chosen, max_score = min(missed, key=lambda item: item[0])
    return {
        "kind": "false_negative",
        "selection_rule": "largest_missed_nodule_within_v2_ceiling",
        "scan_ordinal": int(chosen.scan_ordinal),
        "diameter_mm": float(chosen.diameter_mm),
        "center_xyz_mm": [float(v) for v in chosen.center_xyz_mm],
        "matched_positive_candidates": len(chosen.candidate_indices),
        "max_score": float(max_score),
        "threshold": float(threshold),
    }


def _highest_fp_failure(
    inputs: EvaluationInputs,
    threshold: float,
) -> dict[str, Any] | None:
    """Fallback when no nodules are missed: pick the highest-scoring false positive."""
    ordinal_map = {uid: idx for idx, uid in enumerate(sorted(inputs.scan_uids))}
    false_positives: list[
        tuple[tuple[float, int, float, float, float], int, CandidateInfoTuple, float]
    ] = []
    for cand, score_val in zip(inputs.candidates, inputs.scores):
        score = float(score_val)
        if cand.isNodule_bool or score <= threshold:
            continue
        scan_ordinal = ordinal_map[cand.series_uid]
        sort_key = (
            -score,
            scan_ordinal,
            float(cand.center_xyz[0]),
            float(cand.center_xyz[1]),
            float(cand.center_xyz[2]),
        )
        false_positives.append((sort_key, scan_ordinal, cand, score))

    if not false_positives:
        return None
    _, scan_ordinal, chosen, score = min(false_positives, key=lambda item: item[0])
    return {
        "kind": "false_positive",
        "selection_rule": "highest_scoring_false_positive_fallback",
        "scan_ordinal": int(scan_ordinal),
        "center_xyz_mm": [float(v) for v in chosen.center_xyz],
        "score": float(score),
        "threshold": float(threshold),
    }


def select_failure_case(
    inputs: EvaluationInputs,
    nodule_matches: Sequence[NoduleMatch],
    threshold: float,
) -> dict[str, Any] | None:
    """Select one de-identified test failure case following pre-registered STORY §9."""
    missed = _missed_nodule_failure(nodule_matches, inputs.scores, threshold)
    if missed is not None:
        return missed
    return _highest_fp_failure(inputs, threshold)


def _select_act1_nodule(
    scan_nodules: Sequence[NoduleMatch],
    target_xyz: tuple[float, float, float],
) -> NoduleMatch | None:
    """Pick the protagonist scan annotation closest to ``target_xyz``."""
    if not scan_nodules:
        return None
    return min(
        scan_nodules,
        key=lambda m: sum((m.center_xyz_mm[i] - target_xyz[i]) ** 2 for i in range(3)),
    )


def _act1_nodule_entry(
    scan_nodules: Sequence[NoduleMatch],
    target_xyz: tuple[float, float, float],
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any] | None:
    """Summarize the single Act I protagonist nodule verdict and max score."""
    act1 = _select_act1_nodule(scan_nodules, target_xyz)
    if act1 is None:
        return None
    act1_score = _nodule_max_score(act1, scores)
    return {
        "diameter_mm": float(act1.diameter_mm),
        "found": bool(act1_score is not None and act1_score > threshold),
        "max_score": act1_score,
    }


def _protagonist_nodule_entries(
    scan_nodules: Sequence[NoduleMatch],
    scores: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    """Build de-identified per-nodule verdict entries for the protagonist scan."""
    entries: list[dict[str, Any]] = []
    for match in scan_nodules:
        max_score = _nodule_max_score(match, scores)
        entries.append(
            {
                "diameter_mm": float(match.diameter_mm),
                "center_xyz_mm": [float(v) for v in match.center_xyz_mm],
                "found": bool(max_score is not None and max_score > threshold),
                "max_score": max_score,
            }
        )
    return entries


def _protagonist_candidate_rows(
    scan_pairs: Sequence[tuple[CandidateInfoTuple, float]],
    threshold: float,
) -> list[list[Any]]:
    """Format protagonist scan candidate coordinates, labels, scores, and decisions."""
    return [
        [
            float(cand.center_xyz[0]),
            float(cand.center_xyz[1]),
            float(cand.center_xyz[2]),
            int(cand.isNodule_bool),
            float(score),
            bool(score > threshold),
        ]
        for cand, score in scan_pairs
    ]


def protagonist_block(
    inputs: EvaluationInputs,
    nodule_matches: Sequence[NoduleMatch],
    threshold: float,
) -> dict[str, Any] | None:
    """Return de-identified per-candidate and per-nodule scores for the Act I protagonist."""
    spec = inputs.protagonist
    if spec is None or spec.series_uid not in inputs.scan_uids:
        return None

    scan_pairs = [
        (cand, float(score))
        for cand, score in zip(inputs.candidates, inputs.scores)
        if cand.series_uid == spec.series_uid
    ]
    scan_nodules = [m for m in nodule_matches if m.series_uid == spec.series_uid]
    pos_count = sum(1 for cand, _ in scan_pairs if cand.isNodule_bool)
    fp_at_t = sum(
        1 for cand, score in scan_pairs if not cand.isNodule_bool and score > threshold
    )
    return {
        "scan": "act1_protagonist",
        "candidates_total": len(scan_pairs),
        "positives": pos_count,
        "false_positives_at_threshold": fp_at_t,
        "act1_nodule": _act1_nodule_entry(
            scan_nodules, spec.annotation_xyz_mm, inputs.scores, threshold
        ),
        "nodules": _protagonist_nodule_entries(scan_nodules, inputs.scores, threshold),
        "candidates": _protagonist_candidate_rows(scan_pairs, threshold),
    }


def compute_roc_auc_np(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Compute ROC-AUC using the package's tie-aware Mann-Whitney U implementation."""
    pos_mask = torch.from_numpy(labels.astype(bool))
    pos_count = int(pos_mask.sum().item())
    neg_count = int(labels.size - pos_count)
    auc = _compute_roc_auc(
        pos_mask,
        torch.from_numpy(scores.astype(np.float32)),
        pos_count,
        neg_count,
    )
    return float(auc) if math.isfinite(auc) else None


def assert_no_series_uids_in_report(
    report: dict[str, Any],
    forbidden_uids: Sequence[str],
) -> None:
    """Guard against leaking any raw LUNA16 ``series_uid`` into serialized JSON."""
    serialized = json.dumps(report)
    leaked = [uid for uid in forbidden_uids if uid and uid in serialized]
    if leaked:
        raise AssertionError(
            f"Refusing to emit report containing {len(leaked)} raw series_uid(s)."
        )


def build_report(
    inputs: EvaluationInputs,
    metadata: ReportMetadata,
    *,
    external_threshold: float | None = None,
    threshold_source: str = "validation_fp_budget",
) -> dict[str, Any]:
    """Build the complete de-identified evaluation JSON report for ``val`` or ``test``."""
    nodule_matches = match_nodules(
        inputs.candidates, inputs.annotations, inputs.scan_uids
    )
    froc_points = froc(inputs, nodule_matches)
    threshold = (
        float(external_threshold)
        if external_threshold is not None
        else choose_threshold(froc_points)
    )
    labels = np.array([c.isNodule_bool for c in inputs.candidates], dtype=np.int64)
    positives = int(labels.sum())
    negatives = int(labels.size - positives)

    data_block = {
        **metadata.data_info,
        "scans": len(inputs.scan_uids),
        "candidates": len(inputs.candidates),
        "positives": positives,
        "negatives": negatives,
        "heldout_test_subsets": list(HELDOUT_TEST_SUBSETS),
    }

    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "classifier_evaluation",
        "split": metadata.split,
        "final_test": bool(metadata.final_test),
        "created_utc": utc_now_iso(),
        "git": dict(metadata.git_info),
        "checkpoint": dict(metadata.checkpoint),
        "data": data_block,
        "threshold_rule": {
            "text": THRESHOLD_RULE_TEXT,
            "max_fp_per_scan": THRESHOLD_RULE_MAX_FP_PER_SCAN,
        },
        "chosen_threshold": {
            "value": float(threshold),
            "source": threshold_source,
        },
        "at_chosen_threshold": operating_point(inputs, nodule_matches, threshold),
        "at_threshold_0_5": operating_point(inputs, nodule_matches, 0.5),
        "froc": froc_points,
        "auc": compute_roc_auc_np(labels, inputs.scores),
        "protagonist": protagonist_block(inputs, nodule_matches, threshold),
        "failure_case": (
            select_failure_case(inputs, nodule_matches, threshold)
            if metadata.split == "test"
            else None
        ),
    }
    forbidden = list(inputs.scan_uids)
    if inputs.protagonist is not None:
        forbidden.append(inputs.protagonist.series_uid)
    assert_no_series_uids_in_report(report, forbidden)
    return report
