"""Settings for training the segmentation U-Net (task S4)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pulmonary_cad.config import get_runs_dir
from pulmonary_cad.training.config import _validate_non_negative_int, _validate_positive_int

SEG_CHECKPOINT_METRICS: tuple[str, ...] = ("dice", "recall", "hit_rate", "loss")

_POSITIVE_INT_FIELDS: tuple[str, ...] = ("epochs", "batch_size", "base_channels", "pos_every")
_NON_NEGATIVE_INT_FIELDS: tuple[str, ...] = ("num_workers", "val_stride", "neg_per_scan", "seed")


def _is_real_number(value: object) -> bool:
    """True for int or float values, but not for bools."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float))


def _validate_positive_float(value: float, name: str) -> None:
    """Raise ``ValueError`` when ``value`` is not a finite number above zero."""
    message = f"{name} must be a positive number, got {value!r}"
    if not _is_real_number(value):
        raise ValueError(message)
    if not math.isfinite(value):
        raise ValueError(message)
    if value <= 0:
        raise ValueError(message)


def _validate_seg_checkpoint_metric(value: str) -> None:
    """Raise ``ValueError`` when the best-model metric is not supported."""
    if value not in SEG_CHECKPOINT_METRICS:
        raise ValueError(f"checkpoint_metric must be one of {SEG_CHECKPOINT_METRICS}, got {value!r}")


def _validate_unit_interval(value: float, name: str) -> None:
    """Raise ``ValueError`` when ``value`` is outside ``[0, 1]``."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


@dataclass
class SegTrainingConfig:
    """All settings for one segmentation training run."""

    epochs: int = 30
    batch_size: int = 16
    num_workers: int = 2
    learning_rate: float = 1e-3
    val_stride: int = 10
    base_channels: int = 16
    pos_every: int = 3  # 1 nodule window, then 2 random windows
    neg_per_scan: int = 4
    dice_eps: float = 1.0
    per_sample_dice: bool = False
    threshold: float = 0.5
    checkpoint_metric: str = "dice"
    amp: bool = True
    seed: int = 0
    comment: str = "seg"
    runs_dir: str | None = None  # None: use get_runs_dir()

    def __post_init__(self) -> None:
        for name in _POSITIVE_INT_FIELDS:
            _validate_positive_int(getattr(self, name), name)
        for name in _NON_NEGATIVE_INT_FIELDS:
            _validate_non_negative_int(getattr(self, name), name)
        _validate_positive_float(self.learning_rate, "learning_rate")
        _validate_positive_float(self.dice_eps, "dice_eps")
        _validate_unit_interval(self.threshold, "threshold")
        _validate_seg_checkpoint_metric(self.checkpoint_metric)

    def base_runs_dir(self) -> Path:
        """Folder that holds all segmentation runs."""
        base = Path(self.runs_dir) if self.runs_dir else get_runs_dir()
        return base / "segmentation"

    def to_dict(self) -> dict[str, Any]:
        """Plain dict of all settings, for checkpoints and the run summary."""
        return asdict(self)
