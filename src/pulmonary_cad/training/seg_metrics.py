"""Segmentation metrics for the U-Net. Pure CPU, no LUNA16 data.

Each batch is turned into a ``SegCounts`` with ``countSegBatch``; the counts of an epoch
are added together and turned into rates with ``compute_segmentation_metrics``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

from pulmonary_cad.training.metrics import _format_float, _safe_ratio, _validate_threshold

__all__ = [
    "SegCounts",
    "SegEpochMetrics",
    "compute_segmentation_metrics",
    "countSegBatch",
    "format_seg_metrics_line",
]


@dataclass(frozen=True)
class SegCounts:
    """Raw counts for one batch or one epoch; add two with ``+``."""

    true_pos: int = 0  # nodule pixels predicted as nodule
    false_pos: int = 0  # background pixels predicted as nodule
    false_neg: int = 0  # nodule pixels missed
    nodule_samples: int = 0  # samples whose mask has a nodule
    nodule_hits: int = 0  # of those, samples with >= 1 predicted pixel on the nodule
    empty_samples: int = 0  # samples whose mask is empty
    empty_alarms: int = 0  # of those, samples with >= 1 predicted pixel

    def __add__(self, other: SegCounts) -> SegCounts:
        return SegCounts(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))


@dataclass(frozen=True)
class SegEpochMetrics:
    """Segmentation rates for one epoch split (all on a 0-1 scale)."""

    loss: float
    dice: float  # pixel overlap, 2TP / (2TP + FP + FN)
    recall: float  # share of nodule pixels found
    precision: float  # share of predicted pixels that are nodule
    hit_rate: float  # share of nodule samples where the nodule was touched
    false_alarm_rate: float  # share of empty samples with any predicted pixel
    counts: SegCounts

    def to_scalar_dict(self, *, omit_nan: bool = False) -> dict[str, float]:
        """Return scalar metrics keyed by TensorBoard-style tag names."""
        scalars = {
            "loss/all": self.loss,
            "seg/dice": self.dice,
            "seg/recall": self.recall,
            "seg/precision": self.precision,
            "seg/hit_rate": self.hit_rate,
            "seg/false_alarm_rate": self.false_alarm_rate,
        }
        if omit_nan:
            return {k: v for k, v in scalars.items() if not math.isnan(v)}
        return scalars


def _validate_seg_batch(probs: torch.Tensor, masks: torch.Tensor) -> None:
    """Check that ``probs`` and ``masks`` are same-shape batches."""
    if probs.shape != masks.shape:
        raise ValueError(f"probs {tuple(probs.shape)} and masks {tuple(masks.shape)} differ")
    if probs.dim() < 2:
        raise ValueError(f"expected a batch (B, ...), got shape {tuple(probs.shape)}")


@torch.no_grad()
def countSegBatch(probs: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5) -> SegCounts:
    """Count pixels and samples for one batch; a pixel is nodule when ``prob >= threshold``."""
    _validate_threshold(threshold)
    _validate_seg_batch(probs, masks)
    pred = (probs.detach() >= threshold).flatten(start_dim=1).cpu()
    true = (masks.detach() > 0.5).flatten(start_dim=1).cpu()

    has_nodule = true.any(dim=1)
    has_pred = pred.any(dim=1)
    touched = (pred & true).any(dim=1)

    return SegCounts(
        true_pos=int((pred & true).sum()),
        false_pos=int((pred & ~true).sum()),
        false_neg=int((~pred & true).sum()),
        nodule_samples=int(has_nodule.sum()),
        nodule_hits=int((touched & has_nodule).sum()),
        empty_samples=int((~has_nodule).sum()),
        empty_alarms=int((has_pred & ~has_nodule).sum()),
    )


def compute_segmentation_metrics(counts: SegCounts, loss: float) -> SegEpochMetrics:
    """Turn the epoch's counts and mean loss into rates; a rate with no samples is NaN."""
    tp, fp, fn = counts.true_pos, counts.false_pos, counts.false_neg
    return SegEpochMetrics(
        loss=float(loss),
        dice=_safe_ratio(2 * tp, 2 * tp + fp + fn),
        recall=_safe_ratio(tp, tp + fn),
        precision=_safe_ratio(tp, tp + fp),
        hit_rate=_safe_ratio(counts.nodule_hits, counts.nodule_samples),
        false_alarm_rate=_safe_ratio(counts.empty_alarms, counts.empty_samples),
        counts=counts,
    )


def format_seg_metrics_line(prefix: str, metrics: SegEpochMetrics) -> str:
    """One log line, e.g. ``E3 val 0.4123 loss, dice 0.612, recall 0.700, ...``."""
    c = metrics.counts
    parts = [
        f"{_format_float(metrics.loss, '.4f')} loss",
        f"dice {_format_float(metrics.dice, '.3f')}",
        f"recall {_format_float(metrics.recall, '.3f')}",
        f"precision {_format_float(metrics.precision, '.3f')}",
        f"hits {c.nodule_hits}/{c.nodule_samples}",
        f"false alarms {c.empty_alarms}/{c.empty_samples}",
    ]
    return f"{prefix} " + ", ".join(parts)
