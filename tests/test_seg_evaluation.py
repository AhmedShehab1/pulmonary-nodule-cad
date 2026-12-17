"""CPU unit tests for scoring segmentation candidates (S5). Made-up data, no LUNA16."""

from __future__ import annotations

import math

import pytest

from pulmonary_cad.data.masks import AnnotationTuple
from pulmonary_cad.inference import (
    DetectionCounts,
    SegCandidateTuple,
    evaluateCandidates,
    formatDetectionLine,
    matchScanCandidates,
)

NODULE = AnnotationTuple((0.0, 0.0, 0.0), 10.0)  # radius 5 mm


def _cand(x: float, y: float = 0.0, z: float = 0.0, uid: str = "uid") -> SegCandidateTuple:
    return SegCandidateTuple(uid, (x, y, z), (0.0, 0.0, 0.0), 10, 0.9)


def test_candidate_inside_the_radius_finds_the_nodule():
    counts = matchScanCandidates([_cand(3.0, 4.0)], [NODULE])  # 5 mm away: on the edge
    assert counts == DetectionCounts(scans=1, nodules=1, found=1, false_candidates=0)


def test_candidate_just_outside_the_radius_is_false():
    counts = matchScanCandidates([_cand(5.1)], [NODULE])
    assert counts == DetectionCounts(scans=1, nodules=1, found=0, false_candidates=1)


def test_two_candidates_on_one_nodule_count_once_and_neither_is_false():
    counts = matchScanCandidates([_cand(1.0), _cand(-2.0)], [NODULE])
    assert counts == DetectionCounts(scans=1, nodules=1, found=1, false_candidates=0)


def test_scan_without_nodules_has_only_false_candidates():
    counts = matchScanCandidates([_cand(1.0), _cand(50.0)], [])
    assert counts == DetectionCounts(scans=1, nodules=0, found=0, false_candidates=2)
    assert math.isnan(counts.recall)


def test_scan_without_candidates_misses_its_nodules():
    counts = matchScanCandidates([], [NODULE, AnnotationTuple((40.0, 0.0, 0.0), 6.0)])
    assert counts == DetectionCounts(scans=1, nodules=2, found=0, false_candidates=0)


def test_counts_add_up_over_scans():
    candidates_by_uid = {
        "a": [_cand(1.0, uid="a"), _cand(30.0, uid="a")],  # 1 found, 1 false
        "b": [],  # 1 missed
        "c": [_cand(0.0, uid="c")],  # no nodules: 1 false
    }
    annotations_by_uid = {"a": [NODULE], "b": [NODULE]}

    total = evaluateCandidates(candidates_by_uid, annotations_by_uid)

    assert total == DetectionCounts(scans=3, nodules=2, found=1, false_candidates=2)
    assert total.recall == pytest.approx(0.5)
    assert total.false_per_scan == pytest.approx(2 / 3)


def test_empty_counts_give_nan_rates():
    assert math.isnan(DetectionCounts().recall)
    assert math.isnan(DetectionCounts().false_per_scan)


def test_format_detection_line():
    line = formatDetectionLine(DetectionCounts(9, 11, 10, 27), "threshold 0.5")
    assert line == "threshold 0.5: found 10/11 nodules (recall 0.909), 3.0 false candidates per scan (9 scans)"
