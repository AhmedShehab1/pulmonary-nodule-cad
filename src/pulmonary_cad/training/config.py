"""Training configuration schema and CLI argument parsing."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from pulmonary_cad.config import get_runs_dir


def _validate_positive_int(value: int, name: str) -> None:
    """Raise ``ValueError`` when an integer parameter is not strictly positive."""
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _validate_non_negative_int(value: int, name: str) -> None:
    """Raise ``ValueError`` when an integer parameter is negative."""
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _validate_optimizer_params(lr: float, momentum: float) -> None:
    """Validate finite learning rate and momentum bounds."""
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError(f"lr must be finite and positive, got {lr}")
    if not math.isfinite(momentum) or not (0.0 <= momentum < 1.0):
        raise ValueError(
            f"momentum must be finite and in [0.0, 1.0), got {momentum}"
        )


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
        Candidate sampling stride for validation splitting. Must be zero or greater.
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
    """

    epochs: int = 1
    batch_size: int = 32
    num_workers: int = 2
    lr: float = 0.001
    momentum: float = 0.99
    val_stride: int = 10
    conv_channels: int = 8
    comment: str = "baseline"
    runs_dir: Path | None = None
    use_amp: bool = True
    experiment_group: str = "classifier"
    enable_tensorboard: bool = True
    save_checkpoints: bool = True

    def __post_init__(self) -> None:
        for name in ("epochs", "batch_size", "conv_channels"):
            _validate_positive_int(getattr(self, name), name)
        for name in ("num_workers", "val_stride"):
            _validate_non_negative_int(getattr(self, name), name)
        _validate_optimizer_params(self.lr, self.momentum)
        self.experiment_group = _validate_experiment_group(self.experiment_group)

        self.runs_dir = (
            get_runs_dir() if self.runs_dir is None else Path(self.runs_dir).expanduser()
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
            conv_channels=args.conv_channels,
            comment=args.comment,
            runs_dir=args.runs_dir,
            use_amp=args.use_amp,
            experiment_group=args.experiment_group,
            enable_tensorboard=args.enable_tensorboard,
            save_checkpoints=args.save_checkpoints,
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
        default=0.99,
        help="SGD optimizer momentum factor.",
    )
    parser.add_argument(
        "--val-stride",
        type=int,
        default=10,
        help="Stride used to partition validation candidates from the dataset.",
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


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for classifier training runs."""
    parser = argparse.ArgumentParser(
        description="Configure and launch pulmonary nodule classifier training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    _add_runtime_arguments(parser)
    _add_artifact_arguments(parser)
    return parser
