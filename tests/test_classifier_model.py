"""CPU unit tests for the 3D pulmonary nodule classifier architecture."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from pulmonary_cad.models import Conv3dBlock, NoduleClassifier3D


def test_conv3d_block_output_shape_and_validation():
    """Conv3dBlock halves spatial dimensions and rejects non-positive channel counts."""
    block = Conv3dBlock(in_channels=1, conv_channels=8)
    x = torch.randn(2, 1, 32, 48, 48)
    out = block(x)
    assert out.shape == (2, 8, 16, 24, 24)

    with pytest.raises(ValueError):
        Conv3dBlock(in_channels=0, conv_channels=8)
    with pytest.raises(ValueError):
        Conv3dBlock(in_channels=1, conv_channels=-4)
    with pytest.raises(ValueError):
        Conv3dBlock(in_channels=True, conv_channels=8)  # type: ignore[arg-type]


def test_classifier_output_shapes_and_non_contiguous_input():
    """Default classifier outputs (B, 2) logits and probs and handles non-contiguous inputs."""
    model = NoduleClassifier3D()
    assert model.head_linear.in_features == 1152

    x = torch.randn(2, 1, 32, 48, 48)
    logits, probs = model(x)
    assert logits.shape == (2, 2)
    assert probs.shape == (2, 2)

    non_contiguous = torch.randn(2, 1, 48, 32, 48).transpose(2, 3)
    assert not non_contiguous.is_contiguous()
    logits_nc, probs_nc = model(non_contiguous)
    assert logits_nc.shape == (2, 2)
    assert probs_nc.shape == (2, 2)


def test_classifier_softmax_invariants():
    """Output probabilities lie in [0, 1], sum to 1 per sample, and match logits softmax."""
    torch.manual_seed(0)
    model = NoduleClassifier3D()
    model.eval()
    x = torch.randn(4, 1, 32, 48, 48)
    with torch.no_grad():
        logits, probs = model(x)

    assert torch.all((probs >= 0.0) & (probs <= 1.0))
    assert torch.allclose(probs.sum(dim=1), torch.ones(4), atol=1e-6)
    assert torch.allclose(probs, torch.softmax(logits, dim=1), atol=1e-6)


def test_classifier_custom_channels_and_input_shape():
    """Custom conv_channels and input_shape compute head width dynamically."""
    model_narrow = NoduleClassifier3D(conv_channels=4)
    assert model_narrow.head_linear.in_features == 576
    logits_narrow, probs_narrow = model_narrow(torch.randn(2, 1, 32, 48, 48))
    assert logits_narrow.shape == (2, 2)
    assert probs_narrow.shape == (2, 2)

    model_small = NoduleClassifier3D(in_channels=2, conv_channels=8, input_shape=(16, 32, 32))
    assert model_small.head_linear.in_features == 256
    logits_small, probs_small = model_small(torch.randn(2, 2, 16, 32, 32))
    assert logits_small.shape == (2, 2)
    assert probs_small.shape == (2, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_shape": (30, 48, 48)},
        {"input_shape": (32, 48, 50)},
        {"input_shape": (0, 48, 48)},
        {"input_shape": (-16, 48, 48)},
        {"input_shape": (32, 48)},
        {"input_shape": (True, 32, 32)},
        {"in_channels": 0},
        {"conv_channels": 0},
        {"conv_channels": -8},
        {"conv_channels": True},
    ],
)
def test_classifier_rejects_invalid_arguments(kwargs):
    """Invalid input shapes or channel counts raise ValueError."""
    with pytest.raises(ValueError):
        NoduleClassifier3D(**kwargs)


def test_classifier_weight_initialization():
    """Conv3d uses Kaiming normal, Linear head uses Xavier normal, biases are zero, and BatchNorm stays default."""
    torch.manual_seed(0)
    model = NoduleClassifier3D()

    conv_layers = [m for m in model.modules() if isinstance(m, nn.Conv3d)]
    linear_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    bn_layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm3d)]

    assert len(conv_layers) == 8
    assert len(linear_layers) == 1
    assert len(bn_layers) == 1

    for conv in conv_layers:
        assert conv.bias is not None
        assert torch.equal(conv.bias, torch.zeros_like(conv.bias))
        assert torch.isfinite(conv.weight).all()
        assert abs(conv.weight.mean().item()) < 0.1
        expected_std = math.sqrt(2.0 / (conv.out_channels * math.prod(conv.kernel_size)))
        assert conv.weight.std().item() == pytest.approx(expected_std, rel=0.25)

    for linear in linear_layers:
        assert linear.bias is not None
        assert torch.equal(linear.bias, torch.zeros_like(linear.bias))
        assert torch.isfinite(linear.weight).all()
        expected_std = math.sqrt(2.0 / (linear.in_features + linear.out_features))
        assert linear.weight.std().item() < 0.15
        assert linear.weight.std().item() == pytest.approx(expected_std, rel=0.25)

    for bn in bn_layers:
        assert torch.equal(bn.weight, torch.ones_like(bn.weight))
        assert torch.equal(bn.bias, torch.zeros_like(bn.bias))


def test_classifier_gradient_flow():
    """CrossEntropyLoss backward pass populates finite non-zero gradients across all layers."""
    torch.manual_seed(0)
    model = NoduleClassifier3D()
    x = torch.randn(2, 1, 32, 48, 48)
    targets = torch.tensor([0, 1], dtype=torch.long)

    logits, _ = model(x)
    loss = nn.CrossEntropyLoss()(logits, targets)
    loss.backward()

    total_grad_norm = 0.0
    for name, param in model.named_parameters():
        assert param.requires_grad
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        total_grad_norm += param.grad.abs().sum().item()
        if name.endswith(".weight"):
            assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    assert total_grad_norm > 0.0
