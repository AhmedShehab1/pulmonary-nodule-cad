"""Nodule classifier trainer orchestration and CLI entry point."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

from pulmonary_cad.config import get_runs_dir
from pulmonary_cad.data.augmentation import AugmentationConfig
from pulmonary_cad.data.datasets import LunaDataset
from pulmonary_cad.models import NoduleClassifier3D
from pulmonary_cad.training.config import TrainingConfig
from pulmonary_cad.training.metrics import (
    EpochMetrics,
    EpochPredictions,
    compute_classification_metrics,
    format_metrics_lines,
)
from pulmonary_cad.training.run_summary import (
    BestRunState,
    RunContext,
    build_run_summary,
    epoch_record,
    summarize_dataset_split,
)
from pulmonary_cad.utils.logging import configure_logging
from pulmonary_cad.utils.provenance import (
    get_git_info,
    seed_everything,
    utc_now_iso,
    write_json_atomic,
)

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


def _aggregate_epoch_outputs(
    label_chunks: list[torch.Tensor],
    prob_chunks: list[torch.Tensor],
    loss_chunks: list[torch.Tensor],
    split_name: str,
) -> tuple[EpochMetrics, EpochPredictions, int]:
    """Concatenate per-batch CPU chunks into epoch metrics and per-sample predictions."""
    if not label_chunks:
        raise ValueError(f"{split_name} DataLoader yielded zero batches.")

    labels = torch.cat(label_chunks)
    pos_probs = torch.cat(prob_chunks)
    losses = torch.cat(loss_chunks)
    metrics = compute_classification_metrics(labels, pos_probs, losses)
    predictions = EpochPredictions(labels=labels, pos_probs=pos_probs)
    return metrics, predictions, int(labels.numel())


def _write_finite_scalars(
    writer: SummaryWriter,
    metrics: EpochMetrics,
    step: int,
) -> None:
    """Write all finite scalar metrics for one epoch to ``writer``."""
    for tag, value in metrics.to_scalar_dict().items():
        if math.isfinite(value):
            writer.add_scalar(tag, value, global_step=step)


def _log_tb_distributions(
    writer: SummaryWriter,
    predictions: EpochPredictions,
    step: int,
) -> None:
    """Write the PR curve and split positive-probability histograms for one epoch."""
    finite_mask = torch.isfinite(predictions.pos_probs)
    labels = predictions.labels[finite_mask]
    probs = predictions.pos_probs[finite_mask]
    pos_mask = labels == 1
    neg_mask = labels == 0
    has_pos = bool(pos_mask.any())
    has_neg = bool(neg_mask.any())

    if has_pos and has_neg:
        writer.add_pr_curve("pr/curve", labels, probs, global_step=step)
    if has_pos:
        writer.add_histogram("prob/pos", probs[pos_mask], global_step=step)
    if has_neg:
        writer.add_histogram("prob/neg", probs[neg_mask], global_step=step)


def _checkpoint_score(metrics: EpochMetrics, metric_name: str) -> float:
    """Return a higher-is-better score for best-checkpoint selection."""
    if metric_name == "loss":
        return -metrics.loss_all
    return float(getattr(metrics, metric_name))


def _shuffle_balanced_samples(dataloader: DataLoader) -> None:
    """Reshuffle a balanced dataset's class pools when it exposes ``shuffleSamples``."""
    shuffle_fn = getattr(dataloader.dataset, "shuffleSamples", None)
    if callable(shuffle_fn):
        shuffle_fn()


def _close_summary_writer(writer: Any) -> None:
    """Flush and close a single TensorBoard SummaryWriter."""
    try:
        writer.flush()
    finally:
        writer.close()


def _has_native_bf16() -> bool:
    """Return True only when the active CUDA device has hardware bfloat16 support."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(
            torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        )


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
        self.run_dir: Path = runs_dir / self.config.experiment_group / self.run_name
        self.started_utc: str = utc_now_iso()
        self.git_info: dict[str, Any] = get_git_info()

        if self.config.seed is not None:
            seed_everything(self.config.seed)

        self.device: torch.device = (
            device
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model: NoduleClassifier3D = self.init_model()
        self.optimizer: torch.optim.Optimizer = self.init_optimizer()

        self.total_training_samples: int = 0
        self._epoch_predictions: dict[str, EpochPredictions] = {}
        self.trn_writer: SummaryWriter | None = None
        self.val_writer: SummaryWriter | None = None
        self.best_val_score: float = -math.inf
        self.best_epoch: int | None = None
        self.best_val_record: dict[str, Any] | None = None
        self.amp_enabled: bool = self.config.use_amp and self.device.type == "cuda"
        self.amp_dtype: torch.dtype = (
            torch.bfloat16
            if (self.amp_enabled and _has_native_bf16())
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
            "trainable_params=%d amp_enabled=%s amp_dtype=%s config=%s",
            self.run_name,
            self.run_dir,
            self.device,
            trainable_params,
            self.amp_enabled,
            self.amp_dtype,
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

    def _is_balanced_split(self, is_val: bool) -> bool:
        """Return True when the requested split uses class-balanced sampling."""
        return not is_val and self.config.balance_ratio > 0

    def _build_dataset(self, is_val: bool) -> LunaDataset:
        """Create the split's ``LunaDataset``; balancing and augmentation apply to training only."""
        dataset_kwargs: dict[str, Any] = {
            "val_stride": self.config.val_stride,
            "isValSet_bool": is_val,
        }
        if self._is_balanced_split(is_val):
            dataset_kwargs["ratio_int"] = self.config.balance_ratio
            dataset_kwargs["epoch_size"] = self.config.epoch_size
        if not is_val and self.config.augmentation_enabled:
            dataset_kwargs["augmentation"] = self.build_augmentation_config()
        return LunaDataset(**dataset_kwargs)

    def build_augmentation_config(self) -> AugmentationConfig:
        """Translate the training config's augment_* fields into an AugmentationConfig."""
        return AugmentationConfig(
            flip=self.config.augment_flip,
            offset=self.config.augment_offset,
            scale=self.config.augment_scale,
            rotate=self.config.augment_rotate,
            noise=self.config.augment_noise,
        )

    def _build_dataloader(self, is_val: bool, shuffle: bool) -> DataLoader:
        """Construct a CPU-backed DataLoader with device-appropriate host pinning.

        Balanced training loaders do not keep persistent workers: workers hold a
        copy of the dataset, so re-creating them each epoch is what carries the
        main-process ``shuffleSamples()`` reshuffle into the worker processes.
        """
        keep_workers = self.config.num_workers > 0 and not self._is_balanced_split(is_val)
        generator: torch.Generator | None = None
        if shuffle and self.config.seed is not None:
            generator = torch.Generator()
            generator.manual_seed(self.config.seed)
        return DataLoader(
            self._build_dataset(is_val),
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=(self.device.type == "cuda"),
            shuffle=shuffle,
            persistent_workers=keep_workers,
            generator=generator,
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

        metrics, predictions, sample_count = _aggregate_epoch_outputs(
            label_chunks, prob_chunks, loss_chunks, split_name="Training"
        )
        self._epoch_predictions["trn"] = predictions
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

        metrics, predictions, _ = _aggregate_epoch_outputs(
            label_chunks, prob_chunks, loss_chunks, split_name="Validation"
        )
        self._epoch_predictions["val"] = predictions
        return metrics

    def _init_tensorboard_writers(self) -> None:
        """Lazily create train and validation TensorBoard writers under ``run_dir/tb``."""
        if not self.config.enable_tensorboard:
            return
        if self.trn_writer is not None and self.val_writer is not None:
            return

        from torch.utils.tensorboard import SummaryWriter

        tb_dir = self.run_dir / "tb"
        trn_dir = tb_dir / "trn"
        val_dir = tb_dir / "val"
        trn_dir.mkdir(parents=True, exist_ok=True)
        val_dir.mkdir(parents=True, exist_ok=True)

        if self.trn_writer is None:
            self.trn_writer = SummaryWriter(log_dir=str(trn_dir))
        if self.val_writer is None:
            self.val_writer = SummaryWriter(log_dir=str(val_dir))

    def _resolve_tensorboard_writer(self, split: str) -> SummaryWriter:
        """Validate ``split`` and return its initialized TensorBoard writer."""
        if split not in ("trn", "val"):
            raise ValueError(
                f"Unknown metric split {split!r}; expected 'trn' or 'val'."
            )
        self._init_tensorboard_writers()
        writer = self.trn_writer if split == "trn" else self.val_writer
        assert writer is not None
        return writer

    def log_metrics(
        self,
        epoch: int,
        split: str,
        metrics: EpochMetrics,
        predictions: EpochPredictions | None = None,
    ) -> None:
        """Log formatted metrics to console and scalars/distributions to TensorBoard."""
        for line in format_metrics_lines(epoch, split, metrics):
            log.info("%s", line)

        if not self.config.enable_tensorboard:
            return

        writer = self._resolve_tensorboard_writer(split)
        _write_finite_scalars(writer, metrics, self.total_training_samples)
        if predictions is not None:
            _log_tb_distributions(writer, predictions, self.total_training_samples)
        # Flush immediately so network/Drive FUSE mounts persist events each epoch.
        writer.flush()

    def close_writers(self) -> None:
        """Flush and close active TensorBoard writers, resetting references to None."""
        for attr in ("trn_writer", "val_writer"):
            writer = getattr(self, attr)
            if writer is None:
                continue
            try:
                _close_summary_writer(writer)
            finally:
                setattr(self, attr, None)

    def save_checkpoint(
        self,
        path: Path | str,
        epoch: int,
        val_metrics: EpochMetrics,
    ) -> Path:
        """Atomically save pure state dicts and primitive metadata to ``path``."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "epoch": int(epoch),
            "total_training_samples": int(self.total_training_samples),
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "config": self.config.to_dict(),
            "val_metrics": val_metrics.to_scalar_dict(),
        }
        tmp_path = target_path.with_suffix(".pt.tmp")
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, target_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        log.info("Saved checkpoint epoch=%d path=%s", epoch, target_path)
        return target_path

    def load_checkpoint(
        self,
        path: Path | str,
        load_optimizer: bool = True,
    ) -> dict[str, Any]:
        """Safely restore model and optional optimizer state using ``weights_only=True``."""
        checkpoint_path = Path(path)
        checkpoint: dict[str, Any] = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if load_optimizer:
            if "optimizer_state_dict" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scaler_state = checkpoint.get("scaler_state_dict")
            if scaler_state:
                self.scaler.load_state_dict(scaler_state)
        self.total_training_samples = int(checkpoint["total_training_samples"])
        log.info(
            "Loaded checkpoint epoch=%s total_training_samples=%d path=%s",
            checkpoint.get("epoch"),
            self.total_training_samples,
            checkpoint_path,
        )
        return checkpoint

    def _save_epoch_checkpoints(
        self,
        epoch: int,
        val_metrics: EpochMetrics,
        val_record: dict[str, Any],
    ) -> None:
        """Track best validation epoch and persist ``last.pt`` / ``best.pt`` when enabled."""
        score = _checkpoint_score(val_metrics, self.config.checkpoint_metric)
        improved = math.isfinite(score) and score > self.best_val_score
        if improved:
            self.best_val_score = score
            self.best_epoch = epoch
            self.best_val_record = val_record

        if not self.config.save_checkpoints:
            return
        ckpt_dir = self.run_dir / "checkpoints"
        self.save_checkpoint(ckpt_dir / "last.pt", epoch, val_metrics)
        if improved:
            self.save_checkpoint(ckpt_dir / "best.pt", epoch, val_metrics)

    def _write_run_summary(
        self,
        context: RunContext,
        status: str,
        epoch_records: list[dict[str, Any]],
    ) -> Path:
        """Atomically persist ``run_summary.json`` inside ``self.run_dir``."""
        payload = build_run_summary(
            context=context,
            status=status,
            best=BestRunState(
                epoch=self.best_epoch,
                score=self.best_val_score,
                val_record=self.best_val_record,
            ),
            epochs=epoch_records,
        )
        return write_json_atomic(self.run_dir / "run_summary.json", payload)

    def _run_epoch(
        self,
        epoch: int,
        train_dl: DataLoader,
        val_dl: DataLoader,
        val_scan_count: int | None,
    ) -> tuple[dict[str, EpochMetrics], dict[str, Any]]:
        """Execute one train/validation epoch, log metrics, and update checkpoints."""
        t0 = time.perf_counter()
        _shuffle_balanced_samples(train_dl)
        trn_metrics = self.train_epoch(epoch, train_dl)
        self.log_metrics(
            epoch,
            "trn",
            trn_metrics,
            predictions=self._epoch_predictions.pop("trn", None),
        )

        val_metrics = self.validate_epoch(epoch, val_dl)
        self.log_metrics(
            epoch,
            "val",
            val_metrics,
            predictions=self._epoch_predictions.pop("val", None),
        )
        split_metrics = {"trn": trn_metrics, "val": val_metrics}
        record = epoch_record(
            epoch, time.perf_counter() - t0, split_metrics, val_scan_count
        )
        self._save_epoch_checkpoints(epoch, val_metrics, record["val"])
        return split_metrics, record

    def train(self) -> list[dict[str, EpochMetrics]]:
        """Execute configured training and validation epochs and return epoch history."""
        train_dl = self.init_train_dataloader()
        val_dl = self.init_val_dataloader()
        train_summary = summarize_dataset_split(train_dl.dataset)
        val_summary = summarize_dataset_split(val_dl.dataset)
        val_scan_count = (
            int(val_summary["series_count"]) if val_summary is not None else None
        )
        run_context = RunContext(
            run_name=self.run_name,
            started_utc=self.started_utc,
            git_info=self.git_info,
            config=self.config,
            train_data_summary=train_summary,
            val_data_summary=val_summary,
        )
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
        epoch_records: list[dict[str, Any]] = []
        try:
            for epoch in range(1, self.config.epochs + 1):
                epoch_metrics, record = self._run_epoch(
                    epoch, train_dl, val_dl, val_scan_count
                )
                history.append(epoch_metrics)
                epoch_records.append(record)
                self._write_run_summary(run_context, "running", epoch_records)
            self._write_run_summary(run_context, "completed", epoch_records)
        except BaseException:
            self._write_run_summary(run_context, "failed", epoch_records)
            raise
        finally:
            self.close_writers()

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
