"""Training configuration schema and CLI argument parsing."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from pulmonary_cad.config import get_runs_dir

CHECKPOINT_METRICS: tuple[str, ...] = ("f1", "recall", "auc", "loss")

AUGMENTATION_FIELDS: tuple[str, ...] = (
    "augment_flip",
    "augment_offset",
    "augment_scale",
    "augment_rotate",
    "augment_noise",
)
AUGMENTATION_PRESET: dict[str, Any] = {
    "augment_flip": True,
    "augment_offset": 0.1,
    "augment_scale": 0.2,
    "augment_rotate": True,
    "augment_noise": 25.0,
}
AUGMENTATION_OFF: dict[str, Any] = {
    "augment_flip": False,
    "augment_offset": 0.0,
    "augment_scale": 0.0,
    "augment_rotate": False,
    "augment_noise": 0.0,
}


def _validate_positive_int(value: int, name: str) -> None:
    """Raise ``ValueError`` when an integer parameter is not strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _validate_non_negative_int(value: int, name: str) -> None:
    """Raise ``ValueError`` when an integer parameter is negative."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _validate_optional_seed(value: int | None) -> None:
    """Raise ``ValueError`` when ``seed`` is neither ``None`` nor a non-negative int."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"seed must be None or a non-negative integer, got {value!r}")
    if value < 0:
        raise ValueError(f"seed must be None or a non-negative integer, got {value!r}")


def _validate_optimizer_params(lr: float, momentum: float) -> None:
    """Validate finite learning rate and momentum bounds."""
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"lr must be finite and positive, got {lr}")
    if not math.isfinite(momentum) or not (0.0 <= momentum < 1.0):
        raise ValueError(
            f"momentum must be finite and in [0.0, 1.0), got {momentum}"
        )


def _validate_checkpoint_metric(value: str) -> None:
    """Raise ``ValueError`` when ``value`` is not a supported best-checkpoint metric."""
    if value not in CHECKPOINT_METRICS:
        raise ValueError(
            f"checkpoint_metric must be one of {CHECKPOINT_METRICS}, got {value!r}"
        )


def _validate_augmentation_params(offset: float, scale: float, noise: float) -> None:
    """Validate augmentation magnitudes: offset/scale in ``[0, 1)``, noise ``>= 0``."""
    for name, value in (("augment_offset", offset), ("augment_scale", scale)):
        if not math.isfinite(value) or not (0.0 <= value < 1.0):
            raise ValueError(f"{name} must be finite and in [0.0, 1.0), got {value}")
    if not math.isfinite(noise) or noise < 0.0:
        raise ValueError(f"augment_noise must be finite and non-negative, got {noise}")


def _resolve_augmentation_args(args: argparse.Namespace) -> dict[str, Any]:
    """Fill unset augmentation flags from the ``--augmented`` preset or the off defaults."""
    defaults = AUGMENTATION_PRESET if args.augmented else AUGMENTATION_OFF
    return {
        name: defaults[name] if getattr(args, name) is None else getattr(args, name)
        for name in AUGMENTATION_FIELDS
    }


def _has_valid_relative_parts(group_path: Path) -> bool:
    """Return True when ``group_path`` is non-empty, relative, and has no ``..`` parts."""
    if group_path.is_absolute():
        return False
    if not group_path.parts:
        return False
    return ".." not in group_path.parts


def _validate_experiment_group(value: str) -> str:
    """Validate a relative subdirectory name for grouping experiment runs."""
    if not isinstance(value, str):
        raise ValueError(
            f"experiment_group must be a string, got {type(value).__name__}"
        )
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("experiment_group must be a non-empty relative subdirectory.")
    if not _has_valid_relative_parts(Path(cleaned)):
        raise ValueError(
            f"experiment_group must be a safe relative subdirectory, got {value!r}"
        )
    return cleaned


@dataclass
class TrainingConfig:
    """Configuration parameters for pulmonary nodule classifier training.

    Attributes
    ----------
    epochs:
        Number of training epochs to execute. Must be strictly positive.
    batch_size:
        Number of candidate samples per training batch. Must be strictly positive.
    num_workers:
        Number of DataLoader worker processes. Must be zero or greater.
    lr:
        SGD learning rate. Must be finite and strictly positive.
    momentum:
        SGD momentum factor in ``[0.0, 1.0)``.
    val_stride:
        Patient-level validation stride: every ``val_stride``-th CT series (sorted
        by ``series_uid``) is held out for validation. Must be zero or greater.
    balance_ratio:
        Negatives drawn per positive in training batches; ``0`` keeps the natural
        (about 484:1 on ``candidates_V2.csv``) class distribution. Validation is
        never balanced. Must be zero or greater.
    epoch_size:
        Training samples per epoch when ``balance_ratio > 0``. Must be strictly
        positive.
    augment_flip, augment_offset, augment_scale, augment_rotate, augment_noise:
        Training-only 3D augmentation settings (see
        :class:`pulmonary_cad.data.augmentation.AugmentationConfig`). All off by
        default; the CLI ``--augmented`` preset enables flip, offset 0.1,
        scale 0.2, rotate, and noise 25 HU.
    conv_channels:
        Base convolutional channel width for the 3D classifier backbone. Must be
        strictly positive.
    comment:
        Short descriptive tag appended to the timestamped run directory name.
    runs_dir:
        Base directory where timestamped run outputs are stored. Resolved via
        :func:`pulmonary_cad.config.get_runs_dir` when omitted.
    use_amp:
        Whether automatic mixed precision is enabled when running on CUDA.
    experiment_group:
        Relative subdirectory under ``runs_dir`` used to group experiment runs.
    enable_tensorboard:
        Whether TensorBoard scalar event logging is active during training.
    save_checkpoints:
        Whether ``last.pt`` and ``best.pt`` checkpoints are persisted after validation.
    checkpoint_metric:
        Validation metric used to select ``best.pt``: ``"f1"``, ``"recall"``,
        ``"auc"`` (higher is better), or ``"loss"`` (lower is better).
    """

    epochs: int = 1
    batch_size: int = 32
    num_workers: int = 2
    lr: float = 0.001
    momentum: float = 0.9
    val_stride: int = 10
    balance_ratio: int = 0
    epoch_size: int = 200_000
    augment_flip: bool = False
    augment_offset: float = 0.0
    augment_scale: float = 0.0
    augment_rotate: bool = False
    augment_noise: float = 0.0
    conv_channels: int = 8
    comment: str = "baseline"
    runs_dir: Path | None = None
    use_amp: bool = True
    experiment_group: str = "classifier"
    enable_tensorboard: bool = True
    save_checkpoints: bool = True
    checkpoint_metric: str = "f1"
    seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "epoch_size", "conv_channels"):
            _validate_positive_int(getattr(self, name), name)
        for name in ("num_workers", "val_stride", "balance_ratio"):
            _validate_non_negative_int(getattr(self, name), name)
        _validate_optional_seed(self.seed)
        _validate_optimizer_params(self.lr, self.momentum)
        _validate_checkpoint_metric(self.checkpoint_metric)
        _validate_augmentation_params(
            self.augment_offset, self.augment_scale, self.augment_noise
        )
        self.experiment_group = _validate_experiment_group(self.experiment_group)

        self.runs_dir = (
            get_runs_dir() if self.runs_dir is None else Path(self.runs_dir).expanduser()
        )

    @property
    def augmentation_enabled(self) -> bool:
        """Return True when any training augmentation is active."""
        return bool(
            self.augment_flip
            or self.augment_offset
            or self.augment_scale
            or self.augment_rotate
            or self.augment_noise
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration fields into primitive types safe for checkpointing."""
        payload = asdict(self)
        return {
            key: str(val) if isinstance(val, Path) else val
            for key, val in payload.items()
        }

    @classmethod
    def from_cli(cls, argv: Sequence[str] | None = None) -> TrainingConfig:
        """Parse command-line arguments into a validated ``TrainingConfig``."""
        args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
        return cls(
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            lr=args.lr,
            momentum=args.momentum,
            val_stride=args.val_stride,
            balance_ratio=args.balance_ratio,
            epoch_size=args.epoch_size,
            **_resolve_augmentation_args(args),
            conv_channels=args.conv_channels,
            comment=args.comment,
            runs_dir=args.runs_dir,
            use_amp=args.use_amp,
            experiment_group=args.experiment_group,
            enable_tensorboard=args.enable_tensorboard,
            save_checkpoints=args.save_checkpoints,
            checkpoint_metric=args.checkpoint_metric,
            seed=args.seed,
        )


def _add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    """Register optimization, dataset, and model architecture CLI flags."""
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size per training step.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
        help="Number of background DataLoader worker processes.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="SGD optimizer learning rate.",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="SGD optimizer momentum factor.",
    )
    parser.add_argument(
        "--val-stride",
        type=int,
        default=10,
        help="Hold out every N-th CT series (patient) for validation.",
    )
    parser.add_argument(
        "--balance-ratio",
        type=int,
        default=0,
        help="Negatives per positive in training batches (0 disables balancing).",
    )
    parser.add_argument(
        "--epoch-size",
        type=int,
        default=200_000,
        help="Training samples per epoch when --balance-ratio > 0.",
    )
    parser.add_argument(
        "--conv-channels",
        type=int,
        default=8,
        help="Base convolutional channel count for the 3D classifier backbone.",
    )
    parser.add_argument(
        "--use-amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic mixed precision during CUDA training.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for Python, NumPy, PyTorch, and DataLoader shuffling.",
    )


def _add_augmentation_arguments(parser: argparse.ArgumentParser) -> None:
    """Register training-only 3D augmentation CLI flags (unset flags follow the preset)."""
    parser.add_argument(
        "--augmented",
        action="store_true",
        help="Enable the standard preset: flip, offset 0.1, scale 0.2, rotate, noise 25 HU.",
    )
    parser.add_argument(
        "--augment-flip",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Randomly mirror each axis of training crops.",
    )
    parser.add_argument(
        "--augment-offset",
        type=float,
        default=None,
        help="Max random shift per axis as a fraction of the crop half-width.",
    )
    parser.add_argument(
        "--augment-scale",
        type=float,
        default=None,
        help="Max random per-axis zoom deviation (0.2 samples 0.8-1.2).",
    )
    parser.add_argument(
        "--augment-rotate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Randomly rotate training crops in the transverse plane.",
    )
    parser.add_argument(
        "--augment-noise",
        type=float,
        default=None,
        help="Std of additive Gaussian noise in Hounsfield Units.",
    )


def _add_artifact_arguments(parser: argparse.ArgumentParser) -> None:
    """Register run grouping, TensorBoard, and checkpoint CLI flags."""
    parser.add_argument(
        "--comment",
        type=str,
        default="baseline",
        help="Run tag suffix appended to the timestamped run directory.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Base output directory for run artifacts (defaults to LUNA_RUNS_DIR or ./runs).",
    )
    parser.add_argument(
        "--experiment-group",
        type=str,
        default="classifier",
        help="Relative subdirectory under runs_dir used to organize runs.",
    )
    parser.add_argument(
        "--tensorboard",
        dest="enable_tensorboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable TensorBoard scalar event logging during training.",
    )
    parser.add_argument(
        "--checkpoints",
        dest="save_checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable saving last.pt and best.pt checkpoints after validation.",
    )
    parser.add_argument(
        "--checkpoint-metric",
        type=str,
        choices=CHECKPOINT_METRICS,
        default="f1",
        help="Validation metric used to select best.pt (loss is minimized, others maximized).",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for classifier training runs."""
    parser = argparse.ArgumentParser(
        description="Configure and launch pulmonary nodule classifier training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_runtime_arguments(parser)
    _add_augmentation_arguments(parser)
    _add_artifact_arguments(parser)
    return parser
