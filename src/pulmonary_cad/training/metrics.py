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
    precision: float = math.nan
    recall: float = math.nan
    f1: float = math.nan
    auc: float = math.nan

    def to_scalar_dict(self, *, omit_nan: bool = False) -> dict[str, float]:
        """Return scalar metrics keyed by hierarchical tag names."""
        scalars = {
            "loss/all": self.loss_all,
            "loss/neg": self.loss_neg,
            "loss/pos": self.loss_pos,
            "correct/all": self.correct_all,
            "correct/neg": self.correct_neg,
            "correct/pos": self.correct_pos,
            "pr/precision": self.precision,
            "pr/recall": self.recall,
            "pr/f1": self.f1,
            "roc/auc": self.auc,
        }
        if omit_nan:
            return {k: v for k, v in scalars.items() if not math.isnan(v)}
        return scalars


def _normalize_prediction_tensors(
    labels: torch.Tensor,
    pos_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate 1D prediction tensors and normalize to detached CPU int64/float32."""
    if labels.ndim != 1 or pos_probs.ndim != 1:
        raise ValueError(
            "labels and pos_probs must be 1D tensors, got shapes "
            f"{tuple(labels.shape)} and {tuple(pos_probs.shape)}"
        )

    if labels.numel() == 0:
        raise ValueError("EpochPredictions requires at least one sample.")

    if labels.shape != pos_probs.shape:
        raise ValueError(
            "labels and pos_probs must have identical lengths, got "
            f"{labels.numel()} and {pos_probs.numel()}"
        )

    return (
        (labels.detach() > 0.5).to(device="cpu", dtype=torch.int64),
        pos_probs.detach().to(device="cpu", dtype=torch.float32),
    )


@dataclass(frozen=True, eq=False)
class EpochPredictions:
    """Per-sample binary labels and positive probabilities for one epoch split.

    Attributes
    ----------
    labels:
        1D detached CPU ``torch.int64`` binary tensor with values in ``{0, 1}``
        and shape ``(N,)``.
    pos_probs:
        1D detached CPU ``torch.float32`` tensor of predicted positive-class
        probabilities in ``[0.0, 1.0]`` with shape ``(N,)``.
    """

    labels: torch.Tensor
    pos_probs: torch.Tensor

    def __post_init__(self) -> None:
        labels, pos_probs = _normalize_prediction_tensors(self.labels, self.pos_probs)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "pos_probs", pos_probs)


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


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Return ``numerator / denominator``, or ``math.nan`` when the denominator is zero."""
    if denominator == 0:
        return math.nan
    return float(numerator / denominator)


def _compute_pr_metrics(
    true_pos: int,
    false_pos: int,
    pos_count: int,
) -> tuple[float, float, float]:
    """Compute positive-class precision, recall, and F1 with zero-count guards.

    Precision is NaN when nothing is predicted positive; recall and F1 are NaN
    when there are no positive labels. F1 uses ``2TP / (2TP + FP + FN)`` so a
    model that predicts no positives scores ``0.0`` rather than NaN.
    """
    precision = _safe_ratio(true_pos, true_pos + false_pos)
    if pos_count == 0:
        return precision, math.nan, math.nan
    false_neg = pos_count - true_pos
    recall = _safe_ratio(true_pos, pos_count)
    f1 = _safe_ratio(2 * true_pos, 2 * true_pos + false_pos + false_neg)
    return precision, recall, f1


def _average_ranks(values: torch.Tensor) -> torch.Tensor:
    """Return 1-based float64 ranks of ``values`` with ties given their mean rank."""
    sorted_values, order = torch.sort(values)
    _, inverse, counts = torch.unique_consecutive(
        sorted_values, return_inverse=True, return_counts=True
    )
    ends = torch.cumsum(counts, dim=0).to(torch.float64)
    starts = ends - counts.to(torch.float64) + 1.0
    ranks = torch.empty(values.shape, dtype=torch.float64)
    ranks[order] = ((starts + ends) / 2.0)[inverse]
    return ranks


def _compute_roc_auc(
    pos_label_mask: torch.Tensor,
    pos_probs: torch.Tensor,
    pos_count: int,
    neg_count: int,
) -> float:
    """Compute ROC-AUC via the tie-aware Mann-Whitney U statistic.

    Returns ``math.nan`` when either class is absent.
    """
    if pos_count == 0 or neg_count == 0:
        return math.nan
    pos_rank_sum = float(_average_ranks(pos_probs)[pos_label_mask].sum().item())
    u_stat = pos_rank_sum - pos_count * (pos_count + 1) / 2.0
    return u_stat / (pos_count * neg_count)


def compute_classification_metrics(
    labels: torch.Tensor,
    pos_probs: torch.Tensor,
    losses: torch.Tensor,
    threshold: float = 0.5,
) -> EpochMetrics:
    """Compute loss, accuracy, precision, recall, F1, and ROC-AUC from 1D epoch tensors.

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
        Aggregated losses, accuracies (0-100 scale), per-class counts, and
        positive-class precision, recall, F1, and ROC-AUC (0-1 scale). When
        either class has zero samples, its loss and accuracy are ``math.nan``;
        see :func:`_compute_pr_metrics` and :func:`_compute_roc_auc` for the
        NaN rules of the ranking metrics.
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
    precision, recall, f1 = _compute_pr_metrics(
        true_pos=pos_correct,
        false_pos=neg_count - neg_correct,
        pos_count=pos_count,
    )
    auc = _compute_roc_auc(pos_label_mask, probs_f, pos_count, neg_count)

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
        precision=precision,
        recall=recall,
        f1=f1,
        auc=auc,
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


def _format_ranking_line(prefix: str, metrics: EpochMetrics) -> str:
    """Format precision, recall, F1, and ROC-AUC on a single log line."""
    fields = (
        ("precision", metrics.precision),
        ("recall", metrics.recall),
        ("f1", metrics.f1),
        ("auc", metrics.auc),
    )
    body = ", ".join(f"{_format_float(value, '.4f'):>6} {name}" for name, value in fields)
    return f"{prefix} {body}"


def format_metrics_lines(
    epoch: int,
    split: str,
    metrics: EpochMetrics,
) -> tuple[str, str, str, str]:
    """Return summary lines for overall, negative, positive, and ranking metrics."""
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
        _format_ranking_line(f"E{epoch} {f'{split}_pr':8}", metrics),
    )
