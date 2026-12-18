"""CPU unit tests for the LUNA16 FROC / CPM score (S6). Made-up data, no LUNA16."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pulmonary_cad.data.masks import AnnotationTuple
from pulmonary_cad.inference import FROC_FP_RATES, SegCandidateTuple, computeFroc, formatFroc

NODULE_A = AnnotationTuple((0.0, 0.0, 0.0), 10.0)  # radius 5 mm
NODULE_B = AnnotationTuple((100.0, 0.0, 0.0), 10.0)


def _cand(x: float, uid: str = "s1") -> SegCandidateTuple:
    return SegCandidateTuple(uid, (x, 0.0, 0.0), (0.0, 0.0, 0.0), 10, 0.9)


def test_perfect_scores_give_cpm_one():
    # Both nodules score above every false candidate.
    cands = {"s1": [_cand(0.0), _cand(100.0), _cand(50.0)]}
    scores = {"s1": np.array([0.9, 0.8, 0.1])}
    result = computeFroc(cands, scores, {"s1": [NODULE_A, NODULE_B]})

    assert result.fp_rates == FROC_FP_RATES
    assert result.sensitivities == pytest.approx((1.0,) * 7)
    assert result.cpm == pytest.approx(1.0)


def test_nodule_below_a_false_candidate_needs_a_false_alarm_budget():
    # 8 scans, so the levels allow 1, 2, 4, 8, 16, 32, 64 false candidates in total;
    # 1/8 per scan allows floor(1) = 1.
    uids = [f"s{i}" for i in range(8)]
    cands = {uid: [] for uid in uids}
    scores = {uid: np.zeros(0) for uid in uids}
    cands["s0"] = [_cand(0.0, "s0"), _cand(50.0, "s0"), _cand(60.0, "s0")]
    scores["s0"] = np.array([0.5, 0.9, 0.8])  # nodule A ranks below two false candidates
    result = computeFroc(cands, scores, {"s0": [NODULE_A]})

    assert result.sensitivities == pytest.approx((0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
    assert result.cpm == pytest.approx(6 / 7)


def test_missed_nodule_is_never_found():
    cands = {"s1": [_cand(0.0)]}
    result = computeFroc(cands, {"s1": np.array([0.9])}, {"s1": [NODULE_A, NODULE_B]})
    assert result.sensitivities == pytest.approx((0.5,) * 7)


def test_nodule_uses_its_best_candidate():
    cands = {"s1": [_cand(1.0), _cand(-1.0)]}
    result = computeFroc(cands, {"s1": np.array([0.1, 0.95])}, {"s1": [NODULE_A]})
    assert result.cpm == pytest.approx(1.0)


def test_no_nodules_gives_nan():
    result = computeFroc({"s1": [_cand(0.0)]}, {"s1": np.array([0.5])}, {})
    assert math.isnan(result.cpm)


def test_mismatched_scores_raise():
    with pytest.raises(ValueError):
        computeFroc({"s1": [_cand(0.0)]}, {"s1": np.array([0.5, 0.6])}, {"s1": [NODULE_A]})


def test_format_froc():
    result = computeFroc({"s1": [_cand(0.0)]}, {"s1": np.array([0.9])}, {"s1": [NODULE_A]})
    line = formatFroc(result, "joined")
    assert line.startswith("joined: CPM 1.000")
    assert "0.125: 1.000" in line
