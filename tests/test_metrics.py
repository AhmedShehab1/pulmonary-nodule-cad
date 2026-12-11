"""Unit tests for binary classification metric aggregation and log formatting."""

from __future__ import annotations

import dataclasses
import math
import warnings

import pytest
import torch

from pulmonary_cad.training import (
    EpochMetrics,
    EpochPredictions,
    compute_classification_metrics,
)
from pulmonary_cad.training.metrics import format_metrics_lines


def test_compute_classification_metrics_known_values_and_types():
    """Verify exact losses, accuracies, counts, scalar dict, and Python scalar types."""
    labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
    pos_probs = torch.tensor([0.2, 0.8, 0.9, 0.4])
    losses = torch.tensor([0.1, 0.7, 0.2, 1.2])

    metrics = compute_classification_metrics(labels, pos_probs, losses)

    assert isinstance(metrics, EpochMetrics)
    for attr in (
        "loss_all",
        "loss_neg",
        "loss_pos",
        "correct_all",
        "correct_neg",
        "correct_pos",
    ):
        assert type(getattr(metrics, attr)) is float
    for attr in ("neg_correct", "neg_count", "pos_correct", "pos_count"):
        assert type(getattr(metrics, attr)) is int

    assert metrics.neg_correct == 1
    assert metrics.neg_count == 2
    assert metrics.pos_correct == 1
    assert metrics.pos_count == 2

    assert metrics.loss_all == pytest.approx(0.55)
    assert metrics.loss_neg == pytest.approx(0.4)
    assert metrics.loss_pos == pytest.approx(0.7)
    assert metrics.correct_all == pytest.approx(50.0)
    assert metrics.correct_neg == pytest.approx(50.0)
    assert metrics.correct_pos == pytest.approx(50.0)

    scalars = metrics.to_scalar_dict()
    assert set(scalars.keys()) == {
        "loss/all",
        "loss/neg",
        "loss/pos",
        "correct/all",
        "correct/neg",
        "correct/pos",
        "pr/precision",
        "pr/recall",
        "pr/f1",
        "roc/auc",
    }
    assert scalars["loss/all"] == pytest.approx(0.55)
    assert scalars["loss/neg"] == pytest.approx(0.4)
    assert scalars["loss/pos"] == pytest.approx(0.7)
    assert scalars["correct/all"] == pytest.approx(50.0)
    assert scalars["correct/neg"] == pytest.approx(50.0)
    assert scalars["correct/pos"] == pytest.approx(50.0)

    for attr in ("precision", "recall", "f1", "auc"):
        assert type(getattr(metrics, attr)) is float
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1 == pytest.approx(0.5)
    assert metrics.auc == pytest.approx(0.75)
    assert scalars["roc/auc"] == pytest.approx(0.75)


def test_compute_classification_metrics_distinct_class_accuracies():
    """Verify per-class accuracies differ cleanly when negative and positive rates diverge."""
    labels = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    pos_probs = torch.tensor([0.1, 0.2, 0.3, 0.9, 0.2], dtype=torch.float32)
    losses = torch.tensor([0.1, 0.2, 0.3, 0.2, 1.0], dtype=torch.float32)

    metrics = compute_classification_metrics(labels, pos_probs, losses)

    assert metrics.neg_correct == 3
    assert metrics.neg_count == 3
    assert metrics.pos_correct == 1
    assert metrics.pos_count == 2
    assert metrics.correct_neg == pytest.approx(100.0)
    assert metrics.correct_pos == pytest.approx(50.0)
    assert metrics.correct_all == pytest.approx(80.0)
    assert metrics.loss_neg == pytest.approx(0.2)
    assert metrics.loss_pos == pytest.approx(0.6)
    assert metrics.loss_all == pytest.approx(0.36)


def test_threshold_boundary_classifies_equal_as_negative():
    """Verify pos_prob <= threshold is classified negative across default and custom thresholds."""
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    pos_probs = torch.tensor([0.5, 0.5, 0.5001, 0.5001], dtype=torch.float32)
    losses = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32)

    default_metrics = compute_classification_metrics(labels, pos_probs, losses)
    assert default_metrics.neg_correct == 1
    assert default_metrics.pos_correct == 1
    assert default_metrics.correct_all == pytest.approx(50.0)

    high_thresh = compute_classification_metrics(
        labels, torch.tensor([0.7, 0.7, 0.8, 0.8]), losses, threshold=0.7
    )
    assert high_thresh.neg_correct == 1
    assert high_thresh.pos_correct == 1

    unit_thresh = compute_classification_metrics(
        labels, torch.tensor([1.0, 1.0, 0.9, 0.9]), losses, threshold=1.0
    )
    assert unit_thresh.neg_count == 2
    assert unit_thresh.pos_count == 2
    assert unit_thresh.neg_correct == 2
    assert unit_thresh.pos_correct == 0


@pytest.mark.parametrize(
    ("labels", "present_prefix", "absent_prefix"),
    [
        (torch.tensor([0.0, 0.0, 0.0]), "neg", "pos"),
        (torch.tensor([1.0, 1.0, 1.0]), "pos", "neg"),
    ],
)
def test_zero_class_count_returns_nan_without_warnings(
    labels: torch.Tensor,
    present_prefix: str,
    absent_prefix: str,
):
    """Ensure zero-count classes produce math.nan without runtime warnings."""
    pos_probs = torch.tensor([0.1, 0.4, 0.9])
    losses = torch.tensor([0.2, 0.4, 0.6])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics = compute_classification_metrics(labels, pos_probs, losses)

    assert math.isfinite(getattr(metrics, f"loss_{present_prefix}"))
    assert math.isfinite(getattr(metrics, f"correct_{present_prefix}"))
    assert getattr(metrics, f"{absent_prefix}_count") == 0
    assert getattr(metrics, f"{absent_prefix}_correct") == 0
    assert math.isnan(getattr(metrics, f"loss_{absent_prefix}"))
    assert math.isnan(getattr(metrics, f"correct_{absent_prefix}"))

    assert math.isnan(metrics.auc)

    all_scalars = metrics.to_scalar_dict()
    assert len(all_scalars) == 10
    assert math.isnan(all_scalars[f"loss/{absent_prefix}"])
    assert math.isnan(all_scalars[f"correct/{absent_prefix}"])

    finite_scalars = metrics.to_scalar_dict(omit_nan=True)
    assert f"loss/{absent_prefix}" not in finite_scalars
    assert f"correct/{absent_prefix}" not in finite_scalars
    assert "roc/auc" not in finite_scalars
    assert {
        "loss/all",
        f"loss/{present_prefix}",
        "correct/all",
        f"correct/{present_prefix}",
    } <= set(finite_scalars.keys())
    assert all(math.isfinite(v) for v in finite_scalars.values())


@pytest.mark.parametrize(
    ("labels", "pos_probs", "losses", "threshold"),
    [
        (torch.empty(0), torch.empty(0), torch.empty(0), 0.5),
        (torch.tensor([0.0, 1.0]), torch.tensor([0.2]), torch.tensor([0.1, 0.2]), 0.5),
        (torch.tensor([0.0, 1.0]), torch.tensor([0.2, 0.8]), torch.tensor([0.1]), 0.5),
        (torch.zeros((2, 1)), torch.zeros(2), torch.zeros(2), 0.5),
        (torch.zeros(2), torch.zeros((2, 1)), torch.zeros(2), 0.5),
        (torch.zeros(2), torch.zeros(2), torch.zeros((2, 1)), 0.5),
        (torch.tensor([0.0, 1.0]), torch.tensor([0.2, 0.8]), torch.tensor([0.1, 0.2]), -0.1),
        (torch.tensor([0.0, 1.0]), torch.tensor([0.2, 0.8]), torch.tensor([0.1, 0.2]), 1.1),
        (torch.tensor([0.0, 1.0]), torch.tensor([0.2, 0.8]), torch.tensor([0.1, 0.2]), float("nan")),
        (torch.tensor([0.0, 1.0]), torch.tensor([0.2, 0.8]), torch.tensor([0.1, 0.2]), float("inf")),
        (torch.tensor([0.0, 1.0]), torch.tensor([0.2, 0.8]), torch.tensor([0.1, 0.2]), True),
    ],
)
def test_invalid_inputs_raise_value_error(labels, pos_probs, losses, threshold):
    """Empty, mismatched, non-1D tensors, or out-of-range thresholds raise ValueError."""
    with pytest.raises(ValueError):
        compute_classification_metrics(labels, pos_probs, losses, threshold=threshold)


def test_format_metrics_lines_standard_and_missing_class():
    """Verify formatted log lines include counts and render N/A for absent classes."""
    metrics = compute_classification_metrics(
        torch.tensor([0, 0, 1]),
        torch.tensor([0.1, 0.6, 0.9]),
        torch.tensor([0.1, 0.8, 0.2]),
    )
    lines = format_metrics_lines(epoch=2, split="trn", metrics=metrics)
    assert len(lines) == 4
    assert lines[0].startswith("E2 trn      ")
    assert "50.0% correct" not in lines[0]
    assert "66.7% correct" in lines[0]
    assert "trn_neg" in lines[1]
    assert "(1 of 2)" in lines[1]
    assert "trn_pos" in lines[2]
    assert "(1 of 1)" in lines[2]
    assert "trn_pr" in lines[3]
    for name in ("precision", "recall", "f1", "auc"):
        assert name in lines[3]

    all_neg = compute_classification_metrics(
        torch.tensor([0, 0]),
        torch.tensor([0.1, 0.2]),
        torch.tensor([0.1, 0.3]),
    )
    neg_only_lines = format_metrics_lines(epoch=1, split="val", metrics=all_neg)
    assert "val_pos" in neg_only_lines[2]
    assert "N/A" in neg_only_lines[2]
    assert "(0 of 0)" in neg_only_lines[2]
    assert "N/A auc" in neg_only_lines[3]


@pytest.mark.parametrize(
    ("labels", "pos_probs", "expected_auc"),
    [
        (torch.tensor([0, 0, 1, 1]), torch.tensor([0.1, 0.2, 0.8, 0.9]), 1.0),
        (torch.tensor([0, 0, 1, 1]), torch.tensor([0.8, 0.9, 0.1, 0.2]), 0.0),
        (torch.tensor([0, 1]), torch.tensor([0.5, 0.5]), 0.5),
        (torch.tensor([0, 0, 1, 1]), torch.tensor([0.3, 0.6, 0.6, 0.9]), 0.875),
    ],
)
def test_roc_auc_ranking_and_ties(
    labels: torch.Tensor,
    pos_probs: torch.Tensor,
    expected_auc: float,
):
    """ROC-AUC matches the pairwise ranking definition, counting ties as one half."""
    losses = torch.zeros(labels.numel())
    metrics = compute_classification_metrics(labels, pos_probs, losses)
    assert metrics.auc == pytest.approx(expected_auc)


def test_precision_recall_f1_zero_prediction_and_imbalance():
    """No predicted positives yields NaN precision but finite zero recall and F1."""
    labels = torch.tensor([0, 0, 0, 0, 0, 0, 0, 1, 1])
    losses = torch.zeros(labels.numel())

    all_negative = compute_classification_metrics(
        labels, torch.full((9,), 0.1), losses
    )
    assert math.isnan(all_negative.precision)
    assert all_negative.recall == pytest.approx(0.0)
    assert all_negative.f1 == pytest.approx(0.0)
    assert all_negative.correct_all == pytest.approx(7 / 9 * 100.0)

    one_hit_two_false = compute_classification_metrics(
        labels,
        torch.tensor([0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.2]),
        losses,
    )
    assert one_hit_two_false.precision == pytest.approx(1 / 3)
    assert one_hit_two_false.recall == pytest.approx(1 / 2)
    assert one_hit_two_false.f1 == pytest.approx(2 * 1 / (2 * 1 + 2 + 1))


def test_epoch_predictions_normalizes_and_is_frozen():
    """EpochPredictions detaches to CPU int64/float32 tensors and rejects mutation."""
    labels = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)
    pos_probs = torch.tensor([0.1, 0.7, 0.9], dtype=torch.float64, requires_grad=True)

    preds = EpochPredictions(labels=labels, pos_probs=pos_probs)

    assert preds.labels.dtype == torch.int64
    assert preds.labels.device.type == "cpu"
    assert not preds.labels.requires_grad
    assert torch.equal(preds.labels, torch.tensor([0, 1, 1], dtype=torch.int64))

    assert preds.pos_probs.dtype == torch.float32
    assert preds.pos_probs.device.type == "cpu"
    assert not preds.pos_probs.requires_grad
    assert torch.allclose(
        preds.pos_probs, torch.tensor([0.1, 0.7, 0.9], dtype=torch.float32)
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        preds.labels = torch.tensor([0, 1, 1], dtype=torch.int64)  # type: ignore[misc]


@pytest.mark.parametrize(
    ("labels", "pos_probs"),
    [
        (torch.zeros(2, 1), torch.zeros(2)),
        (torch.zeros(2), torch.zeros(2, 1)),
        (torch.tensor([]), torch.tensor([])),
        (torch.tensor([0, 1]), torch.tensor([0.2, 0.5, 0.8])),
    ],
)
def test_epoch_predictions_invalid_inputs_raise_value_error(
    labels: torch.Tensor,
    pos_probs: torch.Tensor,
):
    """Non-1D, empty, or mismatched-length prediction tensors raise ValueError."""
    with pytest.raises(ValueError):
        EpochPredictions(labels=labels, pos_probs=pos_probs)
