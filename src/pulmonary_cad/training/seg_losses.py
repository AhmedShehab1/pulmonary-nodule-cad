"""Soft Dice loss for the segmentation U-Net .

The loss is ``1 - (2 * sum(p * g) + eps) / (sum(p) + sum(g) + eps)``, where ``p`` is the
predicted probability and ``g`` the true mask. 0 means a perfect overlap, 1 means none.
"""

from __future__ import annotations

import torch

__all__ = ["diceLoss"]


def _validate_eps(eps: float) -> None:
    """Check that ``eps`` is a positive number (not a bool)."""
    is_number = isinstance(eps, (int, float)) and not isinstance(eps, bool)
    if not is_number or eps <= 0:
        raise ValueError(f"eps must be a positive number, got {eps!r}")


def _validate_dice_inputs(probs: torch.Tensor, masks: torch.Tensor, eps: float) -> None:
    """Check that ``probs`` and ``masks`` are same-shape batches and ``eps`` is positive."""
    both_tensors = isinstance(probs, torch.Tensor) and isinstance(masks, torch.Tensor)
    if not both_tensors:
        raise TypeError("probs and masks must be torch tensors")
    if probs.shape != masks.shape:
        raise ValueError(f"probs {tuple(probs.shape)} and masks {tuple(masks.shape)} differ")
    if probs.dim() < 2:
        raise ValueError(f"expected a batch (B, ...), got shape {tuple(probs.shape)}")
    _validate_eps(eps)


def diceLoss(
    probs: torch.Tensor,
    masks: torch.Tensor,
    eps: float = 1.0,
    per_sample: bool = False,
) -> torch.Tensor:
    """Return the soft Dice loss of a batch as a float32 scalar.

    Args:
        probs: predicted probabilities in [0, 1], shape ``(B, 1, H, W)``.
        masks: true masks (0 or 1), same shape as ``probs``.
        eps: smoothing term; keeps the loss defined when both are empty.
        per_sample: if False (default), sum over the whole batch first, then compute one
            Dice. If True, compute one Dice per sample and average them.

    The sums are done in float32 so they cannot overflow under mixed precision.
    """
    _validate_dice_inputs(probs, masks, eps)
    p = probs.float().flatten(start_dim=1)
    g = masks.float().flatten(start_dim=1)

    if per_sample:
        overlap = (p * g).sum(dim=1)
        total = p.sum(dim=1) + g.sum(dim=1)
    else:
        overlap = (p * g).sum()
        total = p.sum() + g.sum()

    dice = (2.0 * overlap + eps) / (total + eps)
    return 1.0 - dice.mean()
