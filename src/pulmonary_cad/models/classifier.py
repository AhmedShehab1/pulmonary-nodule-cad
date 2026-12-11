"""3D convolutional neural network architecture for pulmonary nodule classification."""

from __future__ import annotations

import torch
from torch import nn


def _is_valid_int(value: object) -> bool:
    """Return True when ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_int(value: int, name: str) -> None:
    """Raise ``ValueError`` if ``value`` is not a strictly positive integer."""
    if not _is_valid_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _is_valid_spatial_dim(dim: object, divisor: int) -> bool:
    """Return True when ``dim`` is a positive integer divisible by ``divisor``."""
    if not _is_valid_int(dim):
        return False
    return dim > 0 and dim % divisor == 0


def _validate_input_shape(
    input_shape: tuple[int, int, int],
    divisor: int = 16,
) -> tuple[int, int, int]:
    """Validate and return a 3D spatial shape compatible with the downsampling stages."""
    if len(input_shape) != 3:
        raise ValueError(
            f"input_shape must be a 3-tuple of positive integers divisible by {divisor}, "
            f"got {input_shape!r}"
        )
    if not all(_is_valid_spatial_dim(dim, divisor) for dim in input_shape):
        raise ValueError(
            f"input_shape must be a 3-tuple of positive integers divisible by {divisor}, "
            f"got {input_shape!r}"
        )
    return tuple(input_shape)


class Conv3dBlock(nn.Module):
    """Two 3x3x3 convolutional layers with ReLU activations followed by 2x2x2 max pooling."""

    def __init__(self, in_channels: int, conv_channels: int) -> None:
        super().__init__()
        _validate_positive_int(in_channels, "in_channels")
        _validate_positive_int(conv_channels, "conv_channels")

        self.conv1 = nn.Conv3d(in_channels, conv_channels, kernel_size=3, padding=1, bias=True)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(conv_channels, conv_channels, kernel_size=3, padding=1, bias=True)
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, input_batch: torch.Tensor) -> torch.Tensor:
        """Transform ``(B, in_channels, D, H, W)`` into ``(B, conv_channels, D // 2, H // 2, W // 2)``."""
        out = self.relu1(self.conv1(input_batch))
        out = self.relu2(self.conv2(out))
        return self.maxpool(out)


class NoduleClassifier3D(nn.Module):
    """3D CNN binary classifier for candidate CT sub-volumes.

    Normalizes incoming single-channel Hounsfield Unit volumes with 3D batch
    normalization, extracts hierarchical features through four downsampling
    ``Conv3dBlock`` stages, and produces binary classification logits alongside
    calibrated softmax probabilities.
    """

    def __init__(
        self,
        in_channels: int = 1,
        conv_channels: int = 8,
        input_shape: tuple[int, int, int] = (32, 48, 48),
    ) -> None:
        super().__init__()
        _validate_positive_int(in_channels, "in_channels")
        _validate_positive_int(conv_channels, "conv_channels")
        self.input_shape: tuple[int, int, int] = _validate_input_shape(
            input_shape,
            divisor=16,
        )

        self.tail_batchnorm = nn.BatchNorm3d(in_channels)
        self.backbone = nn.Sequential(
            Conv3dBlock(in_channels, conv_channels),
            Conv3dBlock(conv_channels, conv_channels * 2),
            Conv3dBlock(conv_channels * 2, conv_channels * 4),
            Conv3dBlock(conv_channels * 4, conv_channels * 8),
        )

        d, h, w = self.input_shape
        flat_features = (conv_channels * 8) * (d // 16) * (h // 16) * (w // 16)
        self.head_linear = nn.Linear(flat_features, 2)
        self.head_softmax = nn.Softmax(dim=1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize Conv3d with Kaiming normal, Linear head with Xavier normal, and biases to zero.

        The linear classification head feeds softmax/cross-entropy rather than ReLU,
        so Xavier normal avoids oversized initial logits and early gradient spikes.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(
                    module.weight,
                    a=0,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
            else:
                continue
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass and return ``(logits, probabilities)`` of shape ``(B, 2)``."""
        bn_output = self.tail_batchnorm(input_batch)
        block_out = self.backbone(bn_output)
        conv_flat = torch.flatten(block_out, start_dim=1)
        logits = self.head_linear(conv_flat)
        return logits, self.head_softmax(logits)
