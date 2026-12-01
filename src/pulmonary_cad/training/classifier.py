"""Nodule classifier trainer orchestration and CLI entry point."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

from pulmonary_cad.config import get_runs_dir
from pulmonary_cad.training.config import TrainingConfig
from pulmonary_cad.utils.logging import configure_logging

log = logging.getLogger(
    "pulmonary_cad.training.classifier" if __name__ == "__main__" else __name__
)


class NoduleClassifierTrainer:
    """Coordinates run identity, configuration, and execution for nodule classification."""

    def __init__(self, config: TrainingConfig) -> None:
        self.config = config
        self.run_timestamp: str = datetime.now().strftime("%Y-%m-%d_%H.%M.%S")
        self.run_name: str = f"{self.run_timestamp}_{self.config.comment}"
        runs_dir = (
            self.config.runs_dir if self.config.runs_dir is not None else get_runs_dir()
        )
        self.run_dir: Path = runs_dir / self.run_name

        log.info(
            "Initialized NoduleClassifierTrainer run_name=%s run_dir=%s config=%s",
            self.run_name,
            self.run_dir,
            self.config,
        )

    def train(self) -> None:
        """Execute the configured training workflow."""
        log.info(
            "Dry-run ready for run_name=%s run_dir=%s "
            "(epochs=%d, batch_size=%d, num_workers=%d, use_amp=%s)",
            self.run_name,
            self.run_dir,
            self.config.epochs,
            self.config.batch_size,
            self.config.num_workers,
            self.config.use_amp,
        )


def main(argv: Sequence[str] | None = None) -> NoduleClassifierTrainer:
    """Configure package logging, parse CLI options, and run the trainer."""
    configure_logging()
    config = TrainingConfig.from_cli(argv)
    trainer = NoduleClassifierTrainer(config)
    trainer.train()
    return trainer


def cli(argv: Sequence[str] | None = None) -> int:
    """Console entry point returning an integer process exit code."""
    main(argv)
    return 0


if __name__ == "__main__":
    sys.exit(cli())
