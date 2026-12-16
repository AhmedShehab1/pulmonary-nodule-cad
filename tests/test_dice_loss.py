"""CPU unit tests for the soft Dice loss (task S4). Made-up data, no LUNA16."""

from __future__ import annotations

import pytest
import torch

from pulmonary_cad.training.seg_losses import diceLoss


def _square_mask(size: int = 8, start: int = 2, stop: int = 6) -> torch.Tensor:
    """One-sample mask (1, 1, size, size) with a filled square."""
    mask = torch.zeros(1, 1, size, size)
    mask[..., start:stop, start:stop] = 1.0
    return mask


def test_perfect_prediction_gives_zero():
    mask = _square_mask()
    assert diceLoss(mask.clone(), mask).item() == pytest.approx(0.0, abs=1e-6)


def test_no_overlap_gives_almost_one():
    mask = _square_mask()  # 16 pixels
    wrong = torch.zeros_like(mask)
    wrong[..., 0, 0:4] = 1.0  # 4 pixels, none on the nodule
    # 1 - (0 + 1) / (4 + 16 + 1) = 20 / 21
    assert diceLoss(wrong, mask).item() == pytest.approx(20 / 21, abs=1e-6)


def test_hand_computed_partial_overlap():
    mask = _square_mask()  # 16 pixels
    pred = torch.zeros_like(mask)
    pred[..., 2:6, 2:4] = 1.0  # 8 pixels, all on the nodule
    # 1 - (2*8 + 1) / (8 + 16 + 1) = 1 - 17/25
    assert diceLoss(pred, mask).item() == pytest.approx(1 - 17 / 25, abs=1e-6)


def test_pooled_and_per_sample_differ_on_an_empty_sample():
    nodule = _square_mask()
    empty = torch.zeros_like(nodule)
    pred_nodule = nodule.clone()
    pred_empty = torch.zeros_like(nodule)
    pred_empty[..., 0, 0:2] = 1.0  # 2 false-alarm pixels on the empty sample

    probs = torch.cat([pred_nodule, pred_empty])
    masks = torch.cat([nodule, empty])

    # pooled: 1 - (2*16 + 1) / (18 + 16 + 1) = 1 - 33/35
    assert diceLoss(probs, masks).item() == pytest.approx(1 - 33 / 35, abs=1e-6)
    # per sample: mean(0, 1 - 1/3) = 1/3
    assert diceLoss(probs, masks, per_sample=True).item() == pytest.approx(1 / 3, abs=1e-6)


def test_loss_stays_between_zero_and_one_and_has_gradients():
    torch.manual_seed(0)
    probs = torch.rand(4, 1, 16, 16, requires_grad=True)
    masks = (torch.rand(4, 1, 16, 16) > 0.8).float()

    loss = diceLoss(probs, masks)
    loss.backward()

    assert 0.0 <= loss.item() <= 1.0
    assert probs.grad is not None and torch.isfinite(probs.grad).all()


def test_half_precision_input_gives_float32_loss():
    probs = torch.full((2, 1, 96, 96), 0.5, dtype=torch.float16)
    masks = torch.zeros(2, 1, 96, 96, dtype=torch.float16)
    loss = diceLoss(probs, masks)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)


@pytest.mark.parametrize(
    "probs, masks, eps",
    [
        (torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 4, 5), 1.0),  # shapes differ
        (torch.zeros(4), torch.zeros(4), 1.0),  # no batch axis
        (torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 4, 4), 0.0),  # eps not positive
    ],
)
def test_rejects_bad_inputs(probs, masks, eps):
    with pytest.raises(ValueError):
        diceLoss(probs, masks, eps=eps)


def test_rejects_non_tensors():
    with pytest.raises(TypeError):
        diceLoss([0.0, 1.0], torch.zeros(2))
