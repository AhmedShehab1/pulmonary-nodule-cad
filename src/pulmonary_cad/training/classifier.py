"""Nodule classifier trainer orchestration and CLI entry point."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader

from pulmonary_cad.config import get_runs_dir
from pulmonary_cad.data.datasets import LunaDataset
from pulmonary_cad.models import NoduleClassifier3D
from pulmonary_cad.training.config import TrainingConfig
from pulmonary_cad.utils.logging import configure_logging

log = logging.getLogger(
    "pulmonary_cad.training.classifier" if __name__ == "__main__" else __name__
)


class NoduleClassifierTrainer:
    """Coordinates device placement, model, optimizer, and data loading for nodule classification."""

    def __init__(
        self,
        config: TrainingConfig,
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.run_timestamp: str = datetime.now().strftime("%Y-%m-%d_%H.%M.%S")
        self.run_name: str = f"{self.run_timestamp}_{self.config.comment}"
        runs_dir = (
            self.config.runs_dir if self.config.runs_dir is not None else get_runs_dir()
        )
        self.run_dir: Path = runs_dir / self.run_name

        self.device: torch.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model: NoduleClassifier3D = self.init_model()
        self.optimizer: torch.optim.Optimizer = self.init_optimizer()

        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        log.info(
            "Initialized NoduleClassifierTrainer run_name=%s run_dir=%s device=%s "
            "trainable_params=%d config=%s",
            self.run_name,
            self.run_dir,
            self.device,
            trainable_params,
            self.config,
        )

    def init_model(self) -> NoduleClassifier3D:
        """Instantiate the 3D classifier and move it to the configured compute device."""
        model = NoduleClassifier3D(conv_channels=self.config.conv_channels)
        return model.to(self.device)

    def init_optimizer(self) -> torch.optim.Optimizer:
        """Create the SGD optimizer bound to the model parameters."""
        return torch.optim.SGD(
            self.model.parameters(),
            lr=self.config.lr,
            momentum=self.config.momentum,
        )

    def _build_dataloader(self, is_val: bool, shuffle: bool) -> DataLoader:
        """Construct a CPU-backed DataLoader with device-appropriate host pinning."""
        dataset = LunaDataset(
            val_stride=self.config.val_stride,
            isValSet_bool=is_val,
        )
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=(self.device.type == "cuda"),
            shuffle=shuffle,
            persistent_workers=(self.config.num_workers > 0),
        )

    def init_train_dataloader(self) -> DataLoader:
        """Build the shuffled training DataLoader."""
        return self._build_dataloader(is_val=False, shuffle=True)

    def init_val_dataloader(self) -> DataLoader:
        """Build the deterministic validation DataLoader."""
        return self._build_dataloader(is_val=True, shuffle=False)

    def train(self) -> None:
        """Execute the configured training workflow."""
        log.info(
            "Dry-run ready for run_name=%s run_dir=%s device=%s "
            "(epochs=%d, batch_size=%d, num_workers=%d, use_amp=%s)",
            self.run_name,
            self.run_dir,
            self.device,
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
