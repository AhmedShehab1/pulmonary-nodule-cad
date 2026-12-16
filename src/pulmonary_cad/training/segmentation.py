"""Training loop for the segmentation U-Net (task S4).

One epoch: rebuild the training samples (1 nodule window, then 2 random windows), train
on them in that order, then score the fixed validation set. The best epoch (by
``checkpoint_metric``) is saved as ``best.pt``; the latest as ``last.pt``.

Outputs go to ``<runs>/segmentation/<timestamp>_<comment>/``.
"""

from __future__ import annotations

import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from pulmonary_cad.models import NoduleUNet2D
from pulmonary_cad.training.seg_config import SegTrainingConfig
from pulmonary_cad.training.seg_losses import diceLoss
from pulmonary_cad.training.seg_metrics import (
    SegCounts,
    SegEpochMetrics,
    compute_segmentation_metrics,
    countSegBatch,
    format_seg_metrics_line,
)
from pulmonary_cad.utils.provenance import (
    get_git_info,
    seed_everything,
    utc_now_iso,
    write_json_atomic,
)

log = logging.getLogger(__name__)

__all__ = ["SegmentationTrainer"]


def _has_native_bf16() -> bool:
    """True only when the CUDA GPU supports bfloat16 in hardware (a T4 does not)."""
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 8


def _checkpoint_score(metrics: SegEpochMetrics, metric_name: str) -> float:
    """Higher is better; loss is negated. NaN scores never win."""
    value = -metrics.loss if metric_name == "loss" else getattr(metrics, metric_name)
    return -math.inf if math.isnan(value) else float(value)


def _build_default_dataset(config: SegTrainingConfig, is_val: bool) -> Dataset:
    """The LUNA16 segmentation dataset on one side of the patient split."""
    from pulmonary_cad.data.seg_datasets import LunaSegmentationDataset

    return LunaSegmentationDataset(
        val_stride=config.val_stride,
        isValSet_bool=is_val,
        pos_every=config.pos_every,
        neg_per_scan=config.neg_per_scan,
        seed=config.seed,
    )


class SegmentationTrainer:
    """Train ``NoduleUNet2D`` with Dice loss and Adam.

    ``train_ds`` and ``val_ds`` are optional so tests can pass small made-up datasets;
    by default the LUNA16 segmentation dataset is built from ``config``.
    """

    def __init__(
        self,
        config: SegTrainingConfig | None = None,
        train_ds: Dataset | None = None,
        val_ds: Dataset | None = None,
    ) -> None:
        self.config = config or SegTrainingConfig()
        seed_everything(self.config.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.train_ds = train_ds if train_ds is not None else _build_default_dataset(self.config, False)
        self.val_ds = val_ds if val_ds is not None else _build_default_dataset(self.config, True)

        self.model = NoduleUNet2D(base_channels=self.config.base_channels).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self._init_amp()

        stamp = datetime.now().strftime("%Y-%m-%d_%H.%M.%S")
        self.run_dir = self.config.base_runs_dir() / f"{stamp}_{self.config.comment}"
        self.writers: dict[str, Any] = {}
        self.history: list[dict[str, Any]] = []
        self.best_score = -math.inf
        self.best_epoch = 0
        log.info("Training on %s, outputs in %s", self.device, self.run_dir)

    # ----- setup -----------------------------------------------------------------

    def _init_amp(self) -> None:
        """Mixed precision on GPU only: bfloat16 if supported, else float16 with a scaler."""
        self.amp_enabled = self.config.amp and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if _has_native_bf16() else torch.float16
        use_scaler = self.amp_enabled and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def _dataloader(self, dataset: Dataset) -> DataLoader:
        """``shuffle=False`` keeps the 1-nodule-then-2-random order of each epoch."""
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
            pin_memory=self.device.type == "cuda",
        )

    def _writer(self, split: str) -> Any:
        """TensorBoard writer for ``trn`` or ``val``, created on first use."""
        if split not in self.writers:
            from torch.utils.tensorboard import SummaryWriter

            self.writers[split] = SummaryWriter(log_dir=str(self.run_dir / "tb" / split))
        return self.writers[split]

    # ----- one epoch ---------------------------------------------------------------

    def _forward(self, images: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the model and return ``(loss, probs)``; the loss is computed in float32."""
        with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            _, probs = self.model(images)
        loss = diceLoss(probs, masks, eps=self.config.dice_eps, per_sample=self.config.per_sample_dice)
        return loss, probs

    def _train_step(self, images: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.optimizer.zero_grad(set_to_none=True)
        loss, probs = self._forward(images, masks)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return loss, probs

    def _run_batch(self, batch: Any, train: bool) -> tuple[float, SegCounts]:
        """One batch: returns its loss and its pixel/sample counts."""
        images = batch[0].to(self.device, non_blocking=True)
        masks = batch[1].to(self.device, non_blocking=True)
        step = self._train_step if train else self._forward
        loss, probs = step(images, masks)
        return float(loss.detach()), countSegBatch(probs, masks, self.config.threshold)

    def run_epoch(self, dataset: Dataset, train: bool) -> SegEpochMetrics:
        """Train (``train=True``) or score one pass over ``dataset``."""
        self.model.train(train)
        counts, losses = SegCounts(), []
        with torch.set_grad_enabled(train):
            for batch in self._dataloader(dataset):
                loss, batch_counts = self._run_batch(batch, train)
                losses.append(loss)
                counts = counts + batch_counts
        mean_loss = sum(losses) / len(losses) if losses else math.nan
        return compute_segmentation_metrics(counts, mean_loss)

    # ----- logging and saving ------------------------------------------------------

    def _log(self, epoch: int, split: str, metrics: SegEpochMetrics) -> None:
        log.info(format_seg_metrics_line(f"E{epoch} {split}", metrics))
        writer = self._writer(split)
        for tag, value in metrics.to_scalar_dict(omit_nan=True).items():
            writer.add_scalar(tag, value, epoch)
        writer.flush()

    def save_checkpoint(self, path: Path, epoch: int, val_metrics: SegEpochMetrics) -> Path:
        """Save model, optimizer and settings; written to a temp file first, then moved."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "config": self.config.to_dict(),
            "val_metrics": val_metrics.to_scalar_dict(),
        }
        tmp_path = path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return path

    def _save_epoch(self, epoch: int, val_metrics: SegEpochMetrics) -> None:
        """Always update ``last.pt``; update ``best.pt`` when the score improves."""
        self.save_checkpoint(self.run_dir / "last.pt", epoch, val_metrics)
        score = _checkpoint_score(val_metrics, self.config.checkpoint_metric)
        if score > self.best_score:
            self.best_score, self.best_epoch = score, epoch
            self.save_checkpoint(self.run_dir / "best.pt", epoch, val_metrics)
            log.info("E%d new best %s", epoch, self.config.checkpoint_metric)

    def _write_summary(self) -> None:
        write_json_atomic(
            self.run_dir / "run_summary.json",
            {
                "kind": "segmentation_training_run",
                "finished_utc": utc_now_iso(),
                "device": str(self.device),
                "git": get_git_info(),
                "config": self.config.to_dict(),
                "best_epoch": self.best_epoch,
                "checkpoint_metric": self.config.checkpoint_metric,
                "train_samples": len(self.train_ds),
                "val_samples": len(self.val_ds),
                "history": self.history,
            },
        )

    def close(self) -> None:
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()

    # ----- full run ----------------------------------------------------------------

    def train(self) -> list[dict[str, Any]]:
        """Run all epochs; returns one dict of train/val scores per epoch."""
        try:
            for epoch in range(1, self.config.epochs + 1):
                if hasattr(self.train_ds, "shuffleSamples"):
                    self.train_ds.shuffleSamples()
                trn = self.run_epoch(self.train_ds, train=True)
                val = self.run_epoch(self.val_ds, train=False)
                self._log(epoch, "trn", trn)
                self._log(epoch, "val", val)
                self._save_epoch(epoch, val)
                self.history.append(
                    {"epoch": epoch, "trn": trn.to_scalar_dict(), "val": val.to_scalar_dict()}
                )
                self._write_summary()
        finally:
            self.close()
        return self.history
