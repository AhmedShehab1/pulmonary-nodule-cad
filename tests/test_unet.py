"""CPU unit tests for the 2D segmentation U-Net (task S3). Made-up data, no LUNA16."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from pulmonary_cad.models import NoduleUNet2D, NoduleUNetEnsemble, UNetConvBlock, UNetUpBlock


def test_conv_block_keeps_height_and_width():
    """UNetConvBlock changes the channel count only."""
    block = UNetConvBlock(in_channels=7, out_channels=16)
    out = block(torch.randn(2, 7, 32, 48))
    assert out.shape == (2, 16, 32, 48)


def test_up_block_doubles_height_and_width():
    """UNetUpBlock upsamples by 2 and merges with a skip of the target size."""
    block = UNetUpBlock(in_channels=32, out_channels=16)
    out = block(torch.randn(2, 32, 8, 12), torch.randn(2, 16, 16, 24))
    assert out.shape == (2, 16, 16, 24)


@pytest.mark.parametrize("height, width", [(96, 96), (64, 128), (16, 32)])
def test_unet_output_matches_input_size(height, width):
    """Default 7-in / 1-out U-Net returns logits and probs of the input's height and width."""
    model = NoduleUNet2D(base_channels=4)
    logits, probs = model(torch.randn(2, 7, height, width))
    assert logits.shape == (2, 1, height, width)
    assert probs.shape == (2, 1, height, width)


def test_unet_default_widths_and_pooling_levels():
    """Default model has 5 encoder levels (16..256 channels) and 4 decoder levels."""
    model = NoduleUNet2D()
    assert len(model.down_blocks) == 5
    assert len(model.up_blocks) == 4
    assert model.input_batchnorm.num_features == 7
    assert model.final_conv.in_channels == 16
    assert model.final_conv.out_channels == 1
    widths = [block.block[0].out_channels for block in model.down_blocks]
    assert widths == [16, 32, 64, 128, 256]


def test_unet_probabilities_are_sigmoid_of_logits():
    """Probabilities lie in [0, 1] and equal sigmoid(logits)."""
    torch.manual_seed(0)
    model = NoduleUNet2D(base_channels=4).eval()
    x = torch.randn(2, 7, 32, 32) * 500.0  # HU-like scale
    with torch.no_grad():
        logits, probs = model(x)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))
    assert torch.allclose(probs, torch.sigmoid(logits), atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"in_channels": 0},
        {"out_channels": -1},
        {"base_channels": 0},
        {"base_channels": True},
        {"in_channels": 7.0},
    ],
)
def test_unet_rejects_invalid_arguments(kwargs):
    """Non-positive or non-integer channel counts raise ValueError."""
    with pytest.raises(ValueError):
        NoduleUNet2D(**kwargs)


@pytest.mark.parametrize(
    "shape",
    [
        (2, 7, 90, 96),  # height not divisible by 16
        (2, 7, 96, 100),  # width not divisible by 16
        (2, 3, 96, 96),  # wrong channel count
        (7, 96, 96),  # missing batch dimension
    ],
)
def test_unet_rejects_invalid_input_shape(shape):
    """Inputs that do not fit 7 channels and 4 pooling levels raise ValueError."""
    model = NoduleUNet2D(base_channels=4)
    with pytest.raises(ValueError):
        model(torch.randn(*shape))


def test_unet_weight_initialization():
    """ReLU convs use Kaiming (zero bias), the output conv Xavier (zero bias), BatchNorm stays default."""
    torch.manual_seed(0)
    model = NoduleUNet2D()

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            assert torch.isfinite(module.weight).all()
            if module.bias is not None:
                assert torch.equal(module.bias, torch.zeros_like(module.bias))
        elif isinstance(module, nn.BatchNorm2d):
            assert torch.equal(module.weight, torch.ones_like(module.weight))
            assert torch.equal(module.bias, torch.zeros_like(module.bias))

    # Xavier on a 16 -> 1 1x1 conv: std = sqrt(2 / (16 + 1)) ~ 0.34
    final_std = model.final_conv.weight.std().item()
    assert final_std == pytest.approx((2.0 / 17.0) ** 0.5, rel=0.5)


def test_unet_gradient_flow():
    """A soft-Dice-style loss backpropagates finite, non-zero gradients to every weight."""
    torch.manual_seed(0)
    model = NoduleUNet2D(base_channels=4)
    x = torch.randn(2, 7, 32, 32)
    target = torch.zeros(2, 1, 32, 32)
    target[:, :, 12:20, 12:20] = 1.0

    _, probs = model(x)
    dice = (2 * (probs * target).sum() + 1) / (probs.sum() + target.sum() + 1)
    (1 - dice).backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        if name.endswith(".weight"):
            assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


class _Constant(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = torch.full((batch.shape[0], 1, *batch.shape[-2:]), self.value)
        return torch.logit(probs), probs


@pytest.mark.parametrize(("merge", "expected"), [("mean", 0.5), ("max", 0.8)])
def test_ensemble_merges_probabilities(merge, expected):
    logits, probs = NoduleUNetEnsemble([_Constant(0.2), _Constant(0.8)], merge)(torch.zeros(2, 7, 16, 16))
    assert probs.shape == (2, 1, 16, 16)
    torch.testing.assert_close(probs, torch.full_like(probs, expected))
    torch.testing.assert_close(torch.sigmoid(logits), probs)


def test_ensemble_rejects_bad_settings():
    with pytest.raises(ValueError, match="empty"):
        NoduleUNetEnsemble([])
    with pytest.raises(ValueError, match="merge"):
        NoduleUNetEnsemble([_Constant(0.5)], "median")
