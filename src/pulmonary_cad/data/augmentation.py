"""Random 3D spatial and intensity augmentation for cropped CT candidate patches."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _validate_fraction(value: float, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is finite and in ``[0.0, 1.0)``."""
    if not math.isfinite(value) or not (0.0 <= value < 1.0):
        raise ValueError(f"{name} must be finite and in [0.0, 1.0), got {value!r}")


@dataclass(frozen=True)
class AugmentationConfig:
    """Per-sample augmentation settings applied to ``(1, I, R, C)`` candidate crops.

    Attributes
    ----------
    flip:
        Randomly mirror each of the three axes with probability 0.5.
    offset:
        Maximum random shift per axis as a fraction of the half-width
        (``affine_grid`` units); ``0.1`` is about +/-2.4 voxels across a 48-voxel axis.
    scale:
        Maximum random per-axis zoom factor deviation; ``0.2`` samples ``[0.8, 1.2]``.
    rotate:
        Randomly rotate by any angle in the transverse (row/column) plane.
    noise:
        Standard deviation of additive Gaussian noise in Hounsfield Units.
    """

    flip: bool = False
    offset: float = 0.0
    scale: float = 0.0
    rotate: bool = False
    noise: float = 0.0

    def __post_init__(self) -> None:
        _validate_fraction(self.offset, "offset")
        _validate_fraction(self.scale, "scale")
        if not math.isfinite(self.noise) or self.noise < 0.0:
            raise ValueError(f"noise must be finite and non-negative, got {self.noise!r}")

    @property
    def enabled(self) -> bool:
        """Return True when at least one augmentation is active."""
        return bool(self.flip or self.offset or self.scale or self.rotate or self.noise)


def _uniform(generator: torch.Generator | None) -> float:
    """Draw one float from ``U[0, 1)`` using ``generator`` when provided."""
    return float(torch.rand((), generator=generator).item())


def _transverse_rotation(angle_rad: float) -> torch.Tensor:
    """Return a 4x4 rotation about the index (slice) axis, i.e. in the row/column plane."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return torch.tensor(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )


def build_affine_transform(
    config: AugmentationConfig,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a random 4x4 homogeneous transform in ``affine_grid`` (x, y, z) order.

    Axis 0/1/2 of the transform correspond to column/row/index of the crop.
    """
    transform_t = torch.eye(4, dtype=torch.float32)
    for axis in range(3):
        if config.flip and _uniform(generator) > 0.5:
            transform_t[axis, axis] *= -1.0
        if config.offset:
            transform_t[axis, 3] = config.offset * (_uniform(generator) * 2.0 - 1.0)
        if config.scale:
            transform_t[axis, axis] *= 1.0 + config.scale * (_uniform(generator) * 2.0 - 1.0)
    if config.rotate:
        transform_t = transform_t @ _transverse_rotation(_uniform(generator) * 2.0 * math.pi)
    return transform_t


def apply_affine(candidate_t: torch.Tensor, transform_t: torch.Tensor) -> torch.Tensor:
    """Resample a ``(1, I, R, C)`` crop through a 4x4 transform with border padding."""
    if candidate_t.ndim != 4 or candidate_t.shape[0] != 1:
        raise ValueError(f"Expected a (1, I, R, C) crop, got {tuple(candidate_t.shape)}")
    batch_t = candidate_t.unsqueeze(0).to(torch.float32)
    grid_t = F.affine_grid(
        transform_t[:3].unsqueeze(0).to(torch.float32),
        list(batch_t.shape),
        align_corners=False,
    )
    return F.grid_sample(
        batch_t,
        grid_t,
        padding_mode="border",
        align_corners=False,
    ).squeeze(0)


def augment_candidate(
    candidate_t: torch.Tensor,
    config: AugmentationConfig,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return a randomly augmented copy of a ``(1, I, R, C)`` float crop."""
    if not config.enabled:
        return candidate_t
    augmented_t = apply_affine(candidate_t, build_affine_transform(config, generator))
    if config.noise:
        noise_t = torch.randn(augmented_t.shape, generator=generator)
        augmented_t = augmented_t + noise_t * config.noise
    return augmented_t
