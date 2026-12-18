"""CPU unit tests for scoring segmentation candidates with the classifier (S6). Made-up data."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from pulmonary_cad.inference import (
    CLASSIFIER_CROP_IRC,
    FLIP_DIMS,
    SegCandidateTuple,
    keepNodules,
    loadClassifier,
    readCandidatesCsv,
    scoreCandidates,
    scoreCandidatesAllViews,
    writeCandidatesCsv,
)
from pulmonary_cad.models.classifier import NoduleClassifier3D


class FakeCt:
    """Returns a cube filled with the candidate's x coordinate, and counts the crops."""

    def __init__(self) -> None:
        self.crops = 0

    def getRawCandidate(self, center_xyz, width_irc):
        self.crops += 1
        return np.full(tuple(width_irc), center_xyz[0], dtype=np.float32), None


def _cand(x: float) -> SegCandidateTuple:
    return SegCandidateTuple("uid", (x, 0.0, 0.0), (1.0, 2.0, 3.0), 10, 0.9)


def _tiny_classifier() -> NoduleClassifier3D:
    torch.manual_seed(0)
    return NoduleClassifier3D(conv_channels=2)


def test_score_gives_one_probability_per_candidate():
    ct = FakeCt()
    scores = scoreCandidates(_tiny_classifier(), ct, [_cand(-500.0), _cand(0.0), _cand(300.0)], batch_size=2)

    assert scores.shape == (3,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert ct.crops == 3


def test_score_matches_the_classifier_on_the_same_cube():
    model = _tiny_classifier()
    scores = scoreCandidates(model, FakeCt(), [_cand(100.0)])

    cube_t = torch.full((1, 1, *CLASSIFIER_CROP_IRC), 100.0)
    model.eval()
    with torch.no_grad():
        _, probs = model(cube_t)
    assert scores[0] == pytest.approx(float(probs[0, 1]), abs=1e-6)


def test_no_candidates_gives_no_scores():
    assert scoreCandidates(_tiny_classifier(), FakeCt(), []).shape == (0,)


def test_keep_nodules_uses_the_threshold():
    candidates = [_cand(1.0), _cand(2.0), _cand(3.0)]
    kept = keepNodules(candidates, np.array([0.2, 0.91, 0.95]), 0.91)
    assert kept == candidates[1:]


def test_keep_nodules_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        keepNodules([_cand(1.0)], np.array([0.5, 0.6]), 0.5)


def test_load_classifier_rebuilds_the_saved_model(tmp_path):
    model = _tiny_classifier()
    path = tmp_path / "best.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": {"conv_channels": 2}}, path)

    loaded = loadClassifier(path, torch.device("cpu"))

    assert not loaded.training
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


def test_read_candidates_csv_round_trip(tmp_path):
    cand_a = SegCandidateTuple("a", (1.0, 2.0, -3.5), (1.0, 2.0, 3.0), 12, 0.875)
    cand_b = SegCandidateTuple("b", (4.0, 5.0, 6.0), (0.0, 0.0, 0.0), 3, 0.5)
    path = writeCandidatesCsv([cand_a, cand_b], tmp_path / "candidates.csv")

    by_uid = readCandidatesCsv(path)

    assert set(by_uid) == {"a", "b"}
    (read_a,) = by_uid["a"]
    assert read_a.center_xyz == pytest.approx(cand_a.center_xyz)
    assert read_a.voxel_count == 12
    assert read_a.max_prob == pytest.approx(0.875)
    assert all(math.isnan(v) for v in read_a.center_irc)


def test_all_views_shape_and_first_view_matches_single_scores():
    models = [_tiny_classifier(), NoduleClassifier3D(conv_channels=2)]
    candidates = [_cand(-500.0), _cand(0.0), _cand(300.0)]
    ct = FakeCt()
    views = scoreCandidatesAllViews(models, ct, candidates, batch_size=2)

    assert views.shape == (3, 2, len(FLIP_DIMS))
    assert ct.crops == 3  # each cube cut once for all models and flips
    for k, model in enumerate(models):
        np.testing.assert_allclose(views[:, k, 0], scoreCandidates(model, FakeCt(), candidates), atol=1e-6)


def test_flipped_view_scores_the_mirrored_cube():
    model = _tiny_classifier()
    cube = torch.arange(np.prod(CLASSIFIER_CROP_IRC), dtype=torch.float32).reshape(1, 1, *CLASSIFIER_CROP_IRC)

    class CubeCt:
        def getRawCandidate(self, center_xyz, width_irc):
            return cube[0, 0].numpy(), None

    views = scoreCandidatesAllViews([model], CubeCt(), [_cand(0.0)])
    with torch.no_grad():
        _, probs = model(torch.flip(cube, (4,)))
    assert views[0, 0, 3] == pytest.approx(float(probs[0, 1]), abs=1e-6)


def test_all_views_with_no_candidates_or_no_classifiers():
    assert scoreCandidatesAllViews([_tiny_classifier()], FakeCt(), []).shape == (0, 1, len(FLIP_DIMS))
    with pytest.raises(ValueError):
        scoreCandidatesAllViews([], FakeCt(), [_cand(0.0)])
