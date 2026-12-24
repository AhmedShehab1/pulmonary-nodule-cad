"""Joined-system report: threshold rule, variant choice, frozen test settings, privacy."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pulmonary_cad.data.masks import AnnotationTuple
from pulmonary_cad.inference.joined_report import (
    VARIANTS,
    ScanResult,
    buildJoinedReport,
    chooseThreshold,
    selectVariant,
)
from pulmonary_cad.inference.seg_candidates import SegCandidateTuple

UID = "1.3.6.1.4.1.1.2.3"


def _cand(x: float) -> SegCandidateTuple:
    return SegCandidateTuple(UID, (x, 0.0, 0.0), (0.0, 0.0, x), 10, 0.9)


def _scan(xs, scores, nodules) -> ScanResult:
    views = np.repeat(np.asarray(scores, dtype=np.float32)[:, None, None], 3, axis=1).repeat(4, axis=2)
    return ScanResult(
        [_cand(x) for x in xs], views, [AnnotationTuple((x, 0.0, 0.0), d) for x, d in nodules]
    )


def _scans() -> list[ScanResult]:
    # Scan 0: nodule at 0 found (0.9), nodule at 50 weak (0.2), 5 false alarms.
    # Scan 1: nodule at 0 that no candidate reaches, 5 false alarms.
    return [
        _scan([0, 50, 100, 110, 120, 130, 140], [0.9, 0.2, 0.8, 0.7, 0.6, 0.5, 0.4], [(0, 6.0), (50, 8.0)]),
        _scan([100, 110, 120, 130, 140], [0.75, 0.65, 0.55, 0.45, 0.35], [(0, 5.0)]),
    ]


def test_threshold_keeps_exactly_the_allowed_false_alarms():
    false_scores = np.array([0.1, 0.9, 0.5, 0.7])
    threshold = chooseThreshold(false_scores, n_scans=1, max_fp_per_scan=2)
    assert threshold == 0.5
    assert (false_scores > threshold).sum() == 2


def test_threshold_is_zero_when_the_budget_covers_everything():
    assert chooseThreshold(np.array([0.3, 0.2]), n_scans=1) == 0.0


def test_threshold_needs_scans():
    with pytest.raises(ValueError, match="n_scans"):
        chooseThreshold(np.array([0.3]), n_scans=0)


def test_validation_report_counts():
    report = buildJoinedReport(_scans())
    assert report["unet_only"]["nodules"] == {"found": 2, "total": 3, "recall": 2 / 3}
    assert report["unet_only"]["false_alarms"] == 10
    assert report["unet_only"]["candidates"] == 12
    assert report["headline"]["false_alarms"] == 8  # floor(4 * 2 scans)
    assert report["headline"]["nodules"]["found"] == 1


def test_failure_case_is_the_largest_miss_and_unseen_nodules_have_no_score():
    report = buildJoinedReport(_scans())
    assert report["failure_case"]["diameter_mm"] == 8.0
    unseen = report["nodules"][2]
    assert unseen["unet_found"] is False
    assert unseen["max_score"] is None


def test_no_failure_case_when_everything_is_found():
    report = buildJoinedReport([_scan([0], [0.9], [(0, 6.0)])])
    assert report["failure_case"] is None


def test_frozen_settings_are_applied_unchanged():
    frozen = ("top3_classifiers", {name: 0.85 for name in VARIANTS})
    report = buildJoinedReport(_scans(), frozen=frozen)
    assert report["selected_variant"] == "top3_classifiers"
    assert report["headline"]["threshold"] == 0.85
    assert report["headline"]["false_alarms"] == 0


def test_equal_cpm_prefers_the_simpler_variant():
    variants = {name: {"froc": {"cpm": 0.5}} for name in VARIANTS}
    assert selectVariant(variants) == "best_classifier"
    variants["top3_classifiers"]["froc"]["cpm"] = 0.6
    assert selectVariant(variants) == "top3_classifiers"


def test_protagonist_scan_detail_and_no_uid_in_report():
    report = buildJoinedReport(_scans(), protagonist_ordinal=0)
    detail = report["protagonist_scan"]
    assert detail["candidates_total"] == 7
    assert len(detail["nodules"]) == 2
    assert detail["candidates"][0][-1] is True
    assert UID not in json.dumps(report)


def test_variants_average_the_expected_views():
    views = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    np.testing.assert_allclose(VARIANTS["best_classifier"](views), views[:, 0, 0])
    np.testing.assert_allclose(VARIANTS["best_classifier_flips"](views), views[:, 0].mean(axis=1))
    np.testing.assert_allclose(VARIANTS["top3_classifiers"](views), views[:, :, 0].mean(axis=1))
    np.testing.assert_allclose(VARIANTS["top3_classifiers_flips"](views), views.reshape(2, -1).mean(axis=1))
