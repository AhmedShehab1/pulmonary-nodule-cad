"""Nodule classifier trainer orchestration and CLI entry point."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from pulmonary_cad.config import get_runs_dir
from pulmonary_cad.data.datasets import LunaDataset
from pulmonary_cad.models import NoduleClassifier3D
from pulmonary_cad.training.config import TrainingConfig
from pulmonary_cad.training.metrics import (
    EpochMetrics,
    compute_classification_metrics,
    format_metrics_lines,
)
from pulmonary_cad.utils.logging import configure_logging

log = logging.getLogger(
    "pulmonary_cad.training.classifier" if __name__ == "__main__" else __name__
)


def _extract_target_indices(label_tensor: torch.Tensor) -> torch.Tensor:
    """Convert 1D class indices or 2-column one-hot labels to 1D long targets."""
    if label_tensor.ndim == 1:
        return label_tensor.to(dtype=torch.long)
    if label_tensor.ndim == 2 and label_tensor.shape[1] == 2:
        return label_tensor[:, 1].to(dtype=torch.long)
    raise ValueError(
        f"Expected labels with shape (B,) or (B, 2), got {tuple(label_tensor.shape)}"
    )


def _aggregate_epoch_metrics(
    label_chunks: list[torch.Tensor],
    prob_chunks: list[torch.Tensor],
    loss_chunks: list[torch.Tensor],
    split_name: str,
) -> tuple[EpochMetrics, int]:
    """Concatenate per-batch CPU chunks and compute epoch classification metrics."""
    if not label_chunks:
        raise ValueError(f"{split_name} DataLoader yielded zero batches.")

    labels = torch.cat(label_chunks)
    pos_probs = torch.cat(prob_chunks)
    losses = torch.cat(loss_chunks)
    return compute_classification_metrics(labels, pos_probs, losses), int(labels.numel())


class NoduleClassifierTrainer:
    """Coordinates device placement, model, optimizer, AMP, and training loops."""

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

        self.total_training_samples: int = 0
        self.amp_enabled: bool = self.config.use_amp and self.device.type == "cuda"
        self.amp_dtype: torch.dtype = (
            torch.bfloat16
            if (self.amp_enabled and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.scaler: torch.amp.GradScaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.amp_enabled and self.amp_dtype == torch.float16),
        )

        trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        log.info(
            "Initialized NoduleClassifierTrainer run_name=%s run_dir=%s device=%s "
            "trainable_params=%d amp_enabled=%s config=%s",
            self.run_name,
            self.run_dir,
            self.device,
            trainable_params,
            self.amp_enabled,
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

    def _autocast_context(self) -> torch.amp.autocast:
        """Return the configured AMP autocast context manager."""
        return torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.amp_enabled,
        )

    def compute_batch_loss(
        self,
        batch: tuple[Any, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute mean batch loss and detached float32 CPU per-sample outputs."""
        input_t, label_t, _series_list, _center_list = batch
        non_blocking = self.device.type == "cuda"
        input_g = input_t.to(self.device, non_blocking=non_blocking)
        label_g = label_t.to(self.device, non_blocking=non_blocking)

        target_g = _extract_target_indices(label_g)
        logits_g, probs_g = self.model(input_g)
        sample_loss_g = F.cross_entropy(logits_g, target_g, reduction="none")

        return (
            sample_loss_g.mean(),
            target_g.detach().float().cpu(),
            probs_g[:, 1].detach().float().cpu(),
            sample_loss_g.detach().float().cpu(),
        )

    def train_epoch(self, epoch: int, train_dl: DataLoader) -> EpochMetrics:
        """Run one training epoch and return aggregated classification metrics."""
        self.model.train()
        label_chunks: list[torch.Tensor] = []
        prob_chunks: list[torch.Tensor] = []
        loss_chunks: list[torch.Tensor] = []

        for batch in tqdm(train_dl, desc=f"E{epoch} Train"):
            self.optimizer.zero_grad(set_to_none=True)
            with self._autocast_context():
                mean_loss, batch_labels, batch_probs, batch_losses = (
                    self.compute_batch_loss(batch)
                )
            self.scaler.scale(mean_loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            label_chunks.append(batch_labels)
            prob_chunks.append(batch_probs)
            loss_chunks.append(batch_losses)

        metrics, sample_count = _aggregate_epoch_metrics(
            label_chunks, prob_chunks, loss_chunks, split_name="Training"
        )
        self.total_training_samples += sample_count
        return metrics

    def validate_epoch(self, epoch: int, val_dl: DataLoader) -> EpochMetrics:
        """Run one evaluation pass without gradient updates and return metrics."""
        self.model.eval()
        label_chunks: list[torch.Tensor] = []
        prob_chunks: list[torch.Tensor] = []
        loss_chunks: list[torch.Tensor] = []

        with torch.inference_mode():
            for batch in tqdm(val_dl, desc=f"E{epoch} Val"):
                with self._autocast_context():
                    _, batch_labels, batch_probs, batch_losses = (
                        self.compute_batch_loss(batch)
                    )
                label_chunks.append(batch_labels)
                prob_chunks.append(batch_probs)
                loss_chunks.append(batch_losses)

        metrics, _ = _aggregate_epoch_metrics(
            label_chunks, prob_chunks, loss_chunks, split_name="Validation"
        )
        return metrics

    def log_metrics(self, epoch: int, split: str, metrics: EpochMetrics) -> None:
        """Log formatted overall and per-class metrics for an epoch split."""
        for line in format_metrics_lines(epoch, split, metrics):
            log.info("%s", line)

    def train(self) -> list[dict[str, EpochMetrics]]:
        """Execute configured training and validation epochs and return epoch history."""
        train_dl = self.init_train_dataloader()
        val_dl = self.init_val_dataloader()
        log.info(
            "Starting training run_name=%s epochs=%d train_samples=%d (%d batches) "
            "val_samples=%d (%d batches)",
            self.run_name,
            self.config.epochs,
            len(train_dl.dataset),
            len(train_dl),
            len(val_dl.dataset),
            len(val_dl),
        )

        history: list[dict[str, EpochMetrics]] = []
        for epoch in range(1, self.config.epochs + 1):
            trn_metrics = self.train_epoch(epoch, train_dl)
            self.log_metrics(epoch, "trn", trn_metrics)

            val_metrics = self.validate_epoch(epoch, val_dl)
            self.log_metrics(epoch, "val", val_metrics)

            history.append({"trn": trn_metrics, "val": val_metrics})

        return history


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
