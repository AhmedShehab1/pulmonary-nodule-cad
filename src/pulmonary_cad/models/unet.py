"""2D U-Net for pulmonary nodule segmentation.

Input is one sample batch: ``(B, 7, H, W)`` plain HU values (7 neighbouring slices).
Output is one nodule map for the middle slice: ``(B, 1, H, W)``, same height and width.

* The first layer is a ``BatchNorm2d`` over the 7 input channels, like the classifier's
  ``tail_batchnorm``, so the network sees normalized HU without a fixed rescale.
* 4 pooling levels (5 resolutions), so ``H`` and ``W`` must be divisible by 16.
* Every 3x3 convolution is padded, so the output keeps the input's height and width
  and no cropping of the skip connections is needed.
* ``forward`` returns ``(logits, probabilities)`` like ``NoduleClassifier3D``: the
  sigmoid probabilities feed the Dice loss, the logits stay available for BCE.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

DOWN_LEVELS = 4  # pooling levels; H and W must be divisible by 2 ** DOWN_LEVELS


def _is_valid_int(value: object) -> bool:
    """Return True when ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_positive_int(value: int, name: str) -> None:
    """Raise ``ValueError`` if ``value`` is not a strictly positive integer."""
    if not _is_valid_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_input_batch(
    input_batch: torch.Tensor,
    in_channels: int,
    divisor: int = 2**DOWN_LEVELS,
) -> None:
    """Raise ``ValueError`` unless ``input_batch`` is ``(B, in_channels, H, W)`` with H, W divisible by ``divisor``."""
    if input_batch.dim() != 4 or input_batch.shape[1] != in_channels:
        raise ValueError(
            f"input_batch must have shape (B, {in_channels}, H, W), got {tuple(input_batch.shape)}"
        )
    height, width = input_batch.shape[-2:]
    if height % divisor != 0 or width % divisor != 0:
        raise ValueError(
            f"input height and width must be divisible by {divisor}, got {height} x {width}"
        )


class UNetConvBlock(nn.Module):
    """Two padded 3x3 convolutions, each followed by BatchNorm and ReLU; keeps H and W."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        _validate_positive_int(in_channels, "in_channels")
        _validate_positive_int(out_channels, "out_channels")

        # bias=False: the BatchNorm right after each conv has its own shift.
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, input_batch: torch.Tensor) -> torch.Tensor:
        """Transform ``(B, in_channels, H, W)`` into ``(B, out_channels, H, W)``."""
        return self.block(input_batch)


class UNetUpBlock(nn.Module):
    """2x2 transposed-conv upsampling, concatenation with the skip, then a ``UNetConvBlock``."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        _validate_positive_int(in_channels, "in_channels")
        _validate_positive_int(out_channels, "out_channels")

        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = UNetConvBlock(out_channels * 2, out_channels)

    def forward(self, input_batch: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample ``(B, in_channels, H, W)`` and merge with ``skip`` ``(B, out_channels, 2H, 2W)``."""
        up = self.up(input_batch)
        return self.conv(torch.cat([up, skip], dim=1))


class NoduleUNet2D(nn.Module):
    """U-Net that maps a 7-slice HU stack to a nodule probability map of its middle slice.

    Channel widths are ``base_channels * 2 ** level`` for levels 0..4
    (16, 32, 64, 128, 256 with the default ``base_channels=16``).
    """

    def __init__(
        self,
        in_channels: int = 7,
        out_channels: int = 1,
        base_channels: int = 16,
    ) -> None:
        super().__init__()
        _validate_positive_int(in_channels, "in_channels")
        _validate_positive_int(out_channels, "out_channels")
        _validate_positive_int(base_channels, "base_channels")
        self.in_channels = in_channels

        widths = [base_channels * 2**level for level in range(DOWN_LEVELS + 1)]

        self.input_batchnorm = nn.BatchNorm2d(in_channels)
        self.down_blocks = nn.ModuleList()
        prev = in_channels
        for width in widths:
            self.down_blocks.append(UNetConvBlock(prev, width))
            prev = width
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.up_blocks = nn.ModuleList(
            UNetUpBlock(widths[level + 1], widths[level])
            for level in reversed(range(DOWN_LEVELS))
        )
        self.final_conv = nn.Conv2d(widths[0], out_channels, kernel_size=1)
        self.final_sigmoid = nn.Sigmoid()

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming normal for the ReLU convs, Xavier normal for the 1x1 output conv, biases to zero.

        The 1x1 output conv feeds a sigmoid rather than a ReLU, so Xavier keeps the
        first logits small, as in the classifier's linear head.
        """
        for module in self.modules():
            if module is self.final_conv:
                nn.init.xavier_normal_(module.weight)
            elif isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, a=0, mode="fan_out", nonlinearity="relu")
            else:
                continue
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map ``(B, in_channels, H, W)`` to ``(logits, probabilities)``, each ``(B, out_channels, H, W)``."""
        _validate_input_batch(input_batch, self.in_channels)

        out = self.input_batchnorm(input_batch)
        skips: list[torch.Tensor] = []
        for level, block in enumerate(self.down_blocks):
            if level > 0:
                out = self.pool(out)
            out = block(out)
            skips.append(out)

        skips.pop()  # the bottom level has no skip of its own
        for up_block in self.up_blocks:
            out = up_block(out, skips.pop())

        logits = self.final_conv(out)
        return logits, self.final_sigmoid(logits)


class NoduleUNetEnsemble(nn.Module):
    """Several trained U-Nets read as one: ``mean`` or ``max`` of their probabilities.

    ``max`` marks a voxel when any of the networks does, which favours recall.
    """

    REDUCERS = ("mean", "max")

    def __init__(self, members: Sequence[NoduleUNet2D], merge: str = "mean") -> None:
        super().__init__()
        if not members:
            raise ValueError("members must not be empty")
        if merge not in self.REDUCERS:
            raise ValueError(f"merge must be one of {self.REDUCERS}, got {merge!r}")
        self.members = nn.ModuleList(members)
        self.merge = merge

    def forward(self, input_batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, probabilities)`` of the merged networks, like one ``NoduleUNet2D``."""
        stacked = torch.stack([member(input_batch)[1] for member in self.members])
        probs = stacked.mean(dim=0) if self.merge == "mean" else stacked.amax(dim=0)
        return torch.logit(probs, eps=1e-6), probs
