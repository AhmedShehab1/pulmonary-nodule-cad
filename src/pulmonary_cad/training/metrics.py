"""Pure CPU classification metric aggregation and formatting utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EpochMetrics:
    """Aggregated binary classification metrics for one epoch split."""

    loss_all: float
    loss_neg: float
    loss_pos: float
    correct_all: float
    correct_neg: float
    correct_pos: float
    neg_correct: int
    neg_count: int
    pos_correct: int
    pos_count: int

    def to_scalar_dict(self, *, omit_nan: bool = False) -> dict[str, float]:
        """Return scalar metrics keyed by hierarchical tag names."""
        scalars = {
            "loss/all": self.loss_all,
            "loss/neg": self.loss_neg,
            "loss/pos": self.loss_pos,
            "correct/all": self.correct_all,
            "correct/neg": self.correct_neg,
            "correct/pos": self.correct_pos,
        }
        if omit_nan:
            return {k: v for k, v in scalars.items() if not math.isnan(v)}
        return scalars


def _validate_threshold(threshold: float) -> None:
    """Validate that decision threshold is a finite number in ``[0.0, 1.0]``."""
    if isinstance(threshold, bool) or not math.isfinite(threshold):
        raise ValueError(
            f"threshold must be finite and in [0.0, 1.0], got {threshold!r}"
        )
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"threshold must be finite and in [0.0, 1.0], got {threshold!r}"
        )


def _validate_metric_inputs(
    labels: torch.Tensor,
    pos_probs: torch.Tensor,
    losses: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate metric tensor shapes and threshold, returning CPU float32 tensors."""
    _validate_threshold(threshold)

    if any(t.ndim != 1 for t in (labels, pos_probs, losses)):
        raise ValueError(
            "labels, pos_probs, and losses must be 1D tensors, got shapes "
            f"{tuple(labels.shape)}, {tuple(pos_probs.shape)}, {tuple(losses.shape)}"
        )

    if labels.numel() == 0:
        raise ValueError("Cannot compute classification metrics on empty tensors.")

    if not (labels.shape == pos_probs.shape == losses.shape):
        raise ValueError(
            "labels, pos_probs, and losses must have identical lengths, got "
            f"{labels.numel()}, {pos_probs.numel()}, and {losses.numel()}"
        )

    return (
        labels.detach().to(device="cpu", dtype=torch.float32),
        pos_probs.detach().to(device="cpu", dtype=torch.float32),
        losses.detach().to(device="cpu", dtype=torch.float32),
    )


def _compute_class_metrics(
    mask: torch.Tensor,
    losses: torch.Tensor,
    correct: int,
    count: int,
) -> tuple[float, float]:
    """Compute mean loss and accuracy percentage for one class, guarding zero counts."""
    if count == 0:
        return math.nan, math.nan
    return float(losses[mask].mean().item()), float(correct / count * 100.0)


def compute_classification_metrics(
    labels: torch.Tensor,
    pos_probs: torch.Tensor,
    losses: torch.Tensor,
    threshold: float = 0.5,
) -> EpochMetrics:
    """Compute overall and per-class loss and accuracy from 1D epoch tensors.

    Parameters
    ----------
    labels:
        1D tensor of binary ground-truth labels in ``{0, 1}``.
    pos_probs:
        1D tensor of predicted positive-class probabilities in ``[0.0, 1.0]``.
    losses:
        1D tensor of per-sample cross-entropy losses.
    threshold:
        Decision boundary applied to ``pos_probs``. Samples with
        ``pos_probs <= threshold`` are classified as negative; strictly greater
        probabilities are classified as positive.

    Returns
    -------
    EpochMetrics
        Aggregated losses, accuracies (0-100 scale), and per-class counts. When
        either class has zero samples, its loss and accuracy are ``math.nan``.
    """
    labels_f, probs_f, losses_f = _validate_metric_inputs(
        labels, pos_probs, losses, threshold
    )

    neg_label_mask = labels_f <= 0.5
    pos_label_mask = ~neg_label_mask

    neg_pred_mask = probs_f <= threshold
    pos_pred_mask = ~neg_pred_mask

    neg_count = int(neg_label_mask.sum().item())
    pos_count = int(pos_label_mask.sum().item())
    neg_correct = int((neg_label_mask & neg_pred_mask).sum().item())
    pos_correct = int((pos_label_mask & pos_pred_mask).sum().item())

    loss_all = float(losses_f.mean().item())
    correct_all = float((neg_correct + pos_correct) / labels_f.numel() * 100.0)
    loss_neg, correct_neg = _compute_class_metrics(
        neg_label_mask, losses_f, neg_correct, neg_count
    )
    loss_pos, correct_pos = _compute_class_metrics(
        pos_label_mask, losses_f, pos_correct, pos_count
    )

    return EpochMetrics(
        loss_all=loss_all,
        loss_neg=loss_neg,
        loss_pos=loss_pos,
        correct_all=correct_all,
        correct_neg=correct_neg,
        correct_pos=correct_pos,
        neg_correct=neg_correct,
        neg_count=neg_count,
        pos_correct=pos_correct,
        pos_count=pos_count,
    )


def _format_float(value: float, spec: str, suffix: str = "") -> str:
    """Format a scalar metric value, substituting ``N/A`` when NaN."""
    if math.isnan(value):
        return "N/A"
    return f"{value:{spec}}{suffix}"


def _format_metric_line(
    prefix: str,
    loss: float,
    accuracy: float,
    counts: tuple[int, int] | None = None,
) -> str:
    """Format a single log line for overall or class-specific metrics."""
    loss_str = _format_float(loss, ".4f")
    acc_str = _format_float(accuracy, ".1f", "%")
    base = f"{prefix} {loss_str:>6} loss, {acc_str:>6} correct"
    if counts is None:
        return base
    return f"{base} ({counts[0]} of {counts[1]})"


def format_metrics_lines(
    epoch: int,
    split: str,
    metrics: EpochMetrics,
) -> tuple[str, str, str]:
    """Return formatted summary lines for overall, negative, and positive splits."""
    return (
        _format_metric_line(
            f"E{epoch} {split:8}",
            metrics.loss_all,
            metrics.correct_all,
        ),
        _format_metric_line(
            f"E{epoch} {f'{split}_neg':8}",
            metrics.loss_neg,
            metrics.correct_neg,
            (metrics.neg_correct, metrics.neg_count),
        ),
        _format_metric_line(
            f"E{epoch} {f'{split}_pos':8}",
            metrics.loss_pos,
            metrics.correct_pos,
            (metrics.pos_correct, metrics.pos_count),
        ),
    )
