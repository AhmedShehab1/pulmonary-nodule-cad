"""Training configuration schema and CLI argument parsing."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from pulmonary_cad.config import get_runs_dir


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

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {self.num_workers}")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError(f"lr must be finite and positive, got {self.lr}")
        if not math.isfinite(self.momentum) or not (0.0 <= self.momentum < 1.0):
            raise ValueError(
                f"momentum must be finite and in [0.0, 1.0), got {self.momentum}"
            )
        if self.val_stride < 0:
            raise ValueError(f"val_stride must be non-negative, got {self.val_stride}")
        if self.conv_channels <= 0:
            raise ValueError(
                f"conv_channels must be positive, got {self.conv_channels}"
            )

        self.runs_dir = (
            get_runs_dir() if self.runs_dir is None else Path(self.runs_dir).expanduser()
        )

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
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for classifier training runs."""
    parser = argparse.ArgumentParser(
        description="Configure and launch pulmonary nodule classifier training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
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
        "--use-amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable automatic mixed precision during CUDA training.",
    )
    return parser
