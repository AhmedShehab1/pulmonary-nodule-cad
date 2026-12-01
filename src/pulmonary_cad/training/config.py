"""Training configuration schema and CLI argument parsing."""

from __future__ import annotations

import argparse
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
