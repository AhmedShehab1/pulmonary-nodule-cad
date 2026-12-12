"""Synthetic CPU tests for trainer batch loss, training/validation loops, and AMP guards."""

from __future__ import annotations

import logging
import math

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader, Dataset

from pulmonary_cad.models import NoduleClassifier3D
from pulmonary_cad.training import (
    EpochMetrics,
    NoduleClassifierTrainer,
    TrainingConfig,
)
from pulmonary_cad.training.classifier import _has_native_bf16


class SyntheticNoduleDataset(Dataset):
    """In-memory synthetic 3D candidate dataset matching LunaDataset's 4-tuple contract."""

    def __init__(self, labels: list[int], *, one_hot: bool = True, seed: int = 0) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.samples = torch.randn(len(labels), 1, 32, 48, 48, generator=generator)
        self.labels = labels
        self.one_hot = one_hot

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        is_pos = int(self.labels[index])
        if self.one_hot:
            label_t = torch.tensor([1 - is_pos, is_pos], dtype=torch.long)
        else:
            label_t = torch.tensor(is_pos, dtype=torch.long)
        return (
            self.samples[index],
            label_t,
            f"synthetic_series_{index}",
            torch.tensor([16, 24, 24], dtype=torch.long),
        )


def _make_cpu_trainer(
    tmp_path,
    *,
    epochs: int = 1,
    batch_size: int = 4,
    use_amp: bool = True,
) -> NoduleClassifierTrainer:
    """Create a lightweight CPU NoduleClassifierTrainer for unit testing."""
    torch.manual_seed(42)
    cfg = TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        num_workers=0,
        conv_channels=4,
        runs_dir=tmp_path,
        use_amp=use_amp,
    )
    return NoduleClassifierTrainer(cfg, device=torch.device("cpu"))


def test_partial_last_batch_and_total_sample_tracking(tmp_path):
    """train_epoch handles partial final batches accurately and updates sample counter."""
    trainer = _make_cpu_trainer(tmp_path, batch_size=4)
    dataset = SyntheticNoduleDataset([0, 0, 0, 0, 0, 0, 1, 1, 1, 1], seed=1)
    train_dl = DataLoader(dataset, batch_size=4, shuffle=False)

    metrics_e1 = trainer.train_epoch(1, train_dl)
    assert isinstance(metrics_e1, EpochMetrics)
    assert metrics_e1.neg_count == 6
    assert metrics_e1.pos_count == 4
    assert metrics_e1.neg_count + metrics_e1.pos_count == 10
    assert trainer.total_training_samples == 10

    metrics_e2 = trainer.train_epoch(2, train_dl)
    assert metrics_e2.neg_count + metrics_e2.pos_count == 10
    assert trainer.total_training_samples == 20


def test_train_epoch_updates_model_weights(tmp_path):
    """Training steps update trainable parameters."""
    trainer = _make_cpu_trainer(tmp_path, batch_size=4)
    dataset = SyntheticNoduleDataset([0, 1, 0, 1, 0, 1], seed=2)
    train_dl = DataLoader(dataset, batch_size=4, shuffle=True)

    weight_before = trainer.model.head_linear.weight.detach().clone()
    trainer.train_epoch(1, train_dl)
    weight_after = trainer.model.head_linear.weight.detach().clone()

    assert not torch.equal(weight_before, weight_after)


def test_validate_epoch_is_read_only(tmp_path):
    """validate_epoch leaves weights, BatchNorm buffers, and sample counts untouched."""
    trainer = _make_cpu_trainer(tmp_path, batch_size=4)
    dataset = SyntheticNoduleDataset([0, 0, 1, 1, 0, 1], seed=3)
    val_dl = DataLoader(dataset, batch_size=4, shuffle=False)

    head_weight_before = trainer.model.head_linear.weight.detach().clone()
    bn_mean_before = trainer.model.tail_batchnorm.running_mean.detach().clone()
    bn_var_before = trainer.model.tail_batchnorm.running_var.detach().clone()
    samples_before = trainer.total_training_samples

    metrics = trainer.validate_epoch(1, val_dl)

    assert not trainer.model.training
    assert metrics.neg_count == 3
    assert metrics.pos_count == 3
    assert trainer.total_training_samples == samples_before
    assert torch.equal(trainer.model.head_linear.weight, head_weight_before)
    assert torch.equal(trainer.model.tail_batchnorm.running_mean, bn_mean_before)
    assert torch.equal(trainer.model.tail_batchnorm.running_var, bn_var_before)


def test_compute_batch_loss_supports_1d_labels_and_rejects_invalid_shapes(tmp_path):
    """compute_batch_loss accepts 1D labels, returns float32 CPU tensors, and validates shape."""
    trainer = _make_cpu_trainer(tmp_path, batch_size=3)
    dataset = SyntheticNoduleDataset([0, 1, 0], one_hot=False, seed=4)
    batch = next(iter(DataLoader(dataset, batch_size=3)))

    mean_loss, labels, probs, losses = trainer.compute_batch_loss(batch)
    assert mean_loss.ndim == 0
    assert labels.device.type == "cpu" and labels.dtype == torch.float32
    assert probs.device.type == "cpu" and probs.dtype == torch.float32
    assert losses.device.type == "cpu" and losses.dtype == torch.float32
    assert not labels.requires_grad
    assert not probs.requires_grad
    assert not losses.requires_grad
    assert torch.equal(labels, torch.tensor([0.0, 1.0, 0.0]))
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    bad_batch = (batch[0], torch.zeros(3, 3, dtype=torch.long), batch[2], batch[3])
    with pytest.raises(ValueError, match="Expected labels with shape"):
        trainer.compute_batch_loss(bad_batch)


def test_cpu_amp_disabled_and_empty_dataloader_guard(tmp_path):
    """AMP and GradScaler remain disabled on CPU and empty DataLoaders raise ValueError."""
    trainer = _make_cpu_trainer(tmp_path, use_amp=True)
    assert trainer.amp_enabled is False
    assert trainer.scaler.is_enabled() is False

    empty_dl = DataLoader(SyntheticNoduleDataset([]), batch_size=4)
    with pytest.raises(ValueError, match="Training DataLoader yielded zero batches"):
        trainer.train_epoch(1, empty_dl)
    with pytest.raises(ValueError, match="Validation DataLoader yielded zero batches"):
        trainer.validate_epoch(1, empty_dl)


def test_has_native_bf16_requires_hardware_support(monkeypatch):
    """_has_native_bf16 passes including_emulation=False and rejects emulated bf16."""
    seen_kwargs: list[dict[str, bool]] = []

    def emulated_only_bf16(*, including_emulation: bool = True) -> bool:
        seen_kwargs.append({"including_emulation": including_emulation})
        return including_emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", emulated_only_bf16)
    assert _has_native_bf16() is False
    assert seen_kwargs == [{"including_emulation": False}]

    monkeypatch.setattr(
        torch.cuda,
        "is_bf16_supported",
        lambda *, including_emulation=True: True,
    )
    assert _has_native_bf16() is True


@pytest.mark.parametrize(
    ("cuda_available", "capability", "expected"),
    [
        (False, (8, 0), False),
        (True, (7, 5), False),
        (True, (8, 0), True),
        (True, (8, 9), True),
    ],
)
def test_has_native_bf16_legacy_pytorch_fallback(
    monkeypatch,
    cuda_available: bool,
    capability: tuple[int, int],
    expected: bool,
):
    """Older PyTorch without including_emulation falls back to CUDA compute capability >= 8."""

    def legacy_is_bf16_supported() -> bool:
        return True

    def fake_capability() -> tuple[int, int]:
        if not cuda_available:
            raise AssertionError("get_device_capability should not run without CUDA")
        return capability

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", legacy_is_bf16_supported)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", fake_capability)
    assert _has_native_bf16() is expected


@pytest.mark.parametrize(
    ("native_bf16", "expected"),
    [
        (False, (torch.float16, True)),
        (True, (torch.bfloat16, False)),
    ],
)
def test_cuda_amp_dtype_selection_uses_native_bf16_only(
    tmp_path,
    monkeypatch,
    native_bf16: bool,
    expected: tuple[torch.dtype, bool],
):
    """CUDA trainer picks fp16 + GradScaler on emulated-bf16 GPUs and bf16 on native hardware."""
    expected_dtype, expected_scaler_enabled = expected
    real_grad_scaler = torch.amp.GradScaler
    scaler_enabled_flags: list[bool] = []

    def fake_grad_scaler(device: str, *, enabled: bool = True):
        assert device == "cuda"
        scaler_enabled_flags.append(enabled)
        return real_grad_scaler("cuda", enabled=False)

    def fake_bf16_supported(*, including_emulation: bool = True) -> bool:
        return True if including_emulation else native_bf16

    monkeypatch.setattr(
        NoduleClassifierTrainer,
        "init_model",
        lambda self: NoduleClassifier3D(conv_channels=4),
    )
    monkeypatch.setattr(torch.amp, "GradScaler", fake_grad_scaler)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", fake_bf16_supported)

    cfg = TrainingConfig(
        epochs=1,
        batch_size=4,
        num_workers=0,
        conv_channels=4,
        runs_dir=tmp_path,
        use_amp=True,
    )
    trainer = NoduleClassifierTrainer(cfg, device=torch.device("cuda"))

    assert trainer.amp_enabled is True
    assert trainer.amp_dtype is expected_dtype
    assert scaler_enabled_flags == [expected_scaler_enabled]


def test_end_to_end_train_and_zero_positive_validation(tmp_path, monkeypatch, caplog):
    """train() orchestrates multi-epoch training/validation and logs zero-positive splits."""
    trainer = _make_cpu_trainer(tmp_path, epochs=2, batch_size=4)
    train_ds = SyntheticNoduleDataset([0, 0, 1, 1, 0], seed=5)
    val_ds = SyntheticNoduleDataset([0, 0, 0, 0], seed=6)

    monkeypatch.setattr(
        trainer,
        "init_train_dataloader",
        lambda: DataLoader(train_ds, batch_size=4, shuffle=True),
    )
    monkeypatch.setattr(
        trainer,
        "init_val_dataloader",
        lambda: DataLoader(val_ds, batch_size=4, shuffle=False),
    )

    with caplog.at_level(logging.INFO, logger="pulmonary_cad.training.classifier"):
        history = trainer.train()

    assert len(history) == 2
    assert trainer.total_training_samples == 2 * len(train_ds)
    for epoch_record in history:
        assert set(epoch_record.keys()) == {"trn", "val"}
        assert isinstance(epoch_record["trn"], EpochMetrics)
        assert isinstance(epoch_record["val"], EpochMetrics)
        assert math.isfinite(epoch_record["trn"].loss_pos)
        assert math.isnan(epoch_record["val"].loss_pos)
        assert math.isnan(epoch_record["val"].correct_pos)

    assert "E1 trn" in caplog.text
    assert "E1 val" in caplog.text
    assert "E2 trn" in caplog.text
    assert "E2 val" in caplog.text


def test_end_to_end_train_logs_tensorboard_distributions_and_clears_buffer(
    tmp_path,
    monkeypatch,
):
    """train() logs scalars, pr/curve, and split histograms, then empties cached predictions."""
    torch.manual_seed(42)
    cfg = TrainingConfig(
        epochs=2,
        batch_size=4,
        num_workers=0,
        conv_channels=4,
        runs_dir=tmp_path,
        use_amp=False,
        enable_tensorboard=True,
        save_checkpoints=False,
    )
    trainer = NoduleClassifierTrainer(cfg, device=torch.device("cpu"))
    train_ds = SyntheticNoduleDataset([0, 1, 0, 1, 0, 1], seed=7)
    val_ds = SyntheticNoduleDataset([0, 1, 0, 1], seed=8)

    monkeypatch.setattr(
        trainer,
        "init_train_dataloader",
        lambda: DataLoader(train_ds, batch_size=4, shuffle=False),
    )
    monkeypatch.setattr(
        trainer,
        "init_val_dataloader",
        lambda: DataLoader(val_ds, batch_size=4, shuffle=False),
    )

    trainer.train()

    assert trainer._epoch_predictions == {}
    for split in ("trn", "val"):
        acc = EventAccumulator(str(trainer.run_dir / "tb" / split))
        acc.Reload()
        tags = acc.Tags()
        assert "loss/all" in tags["scalars"]
        assert {"prob/pos", "prob/neg"} <= set(tags["histograms"])
        assert "pr/curve" in tags["tensors"]
