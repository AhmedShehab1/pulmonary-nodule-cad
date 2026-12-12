"""Tests for training reproducibility seeds and run_summary.json provenance output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from pulmonary_cad.training import EpochMetrics, NoduleClassifierTrainer, TrainingConfig


class _StubPatchDataset(Dataset):
    """Lightweight in-memory dataset matching LunaDataset's 4-tuple output."""

    def __init__(self, count: int) -> None:
        self.count = count

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int):
        return (
            torch.zeros(1, 32, 48, 48, dtype=torch.float32),
            torch.tensor([1, 0], dtype=torch.long),
            f"series_{index % 2}",
            torch.tensor([16, 24, 24], dtype=torch.long),
        )


def _make_metrics(**overrides: float | int) -> EpochMetrics:
    defaults: dict[str, float | int] = {
        "loss_all": 0.4,
        "loss_neg": 0.3,
        "loss_pos": 0.6,
        "correct_all": 91.0,
        "correct_neg": 95.0,
        "correct_pos": 50.0,
        "neg_correct": 19,
        "neg_count": 20,
        "pos_correct": 1,
        "pos_count": 2,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "auc": 0.8,
    }
    defaults.update(overrides)
    return EpochMetrics(**defaults)  # type: ignore[arg-type]


def _make_trainer(tmp_path: Path, **overrides: Any) -> NoduleClassifierTrainer:
    defaults: dict[str, Any] = {
        "epochs": 2,
        "batch_size": 4,
        "num_workers": 0,
        "conv_channels": 4,
        "runs_dir": tmp_path,
        "use_amp": False,
        "enable_tensorboard": False,
        "save_checkpoints": True,
        "seed": 7,
    }
    defaults.update(overrides)
    return NoduleClassifierTrainer(TrainingConfig(**defaults), device=torch.device("cpu"))


def _stub_dataloaders(trainer: NoduleClassifierTrainer, monkeypatch) -> None:
    monkeypatch.setattr(
        trainer,
        "init_train_dataloader",
        lambda: DataLoader(_StubPatchDataset(4), batch_size=4),
    )
    monkeypatch.setattr(
        trainer,
        "init_val_dataloader",
        lambda: DataLoader(_StubPatchDataset(2), batch_size=2),
    )


def _is_forbidden_key(key: str) -> bool:
    lowered = key.lower()
    return "accuracy" in lowered or "correct" in lowered


def _scan_dict_for_forbidden_keys(node: dict[str, Any], path: str) -> list[str]:
    hits: list[str] = []
    for key, value in node.items():
        if key == "accuracy_trap_context":
            continue
        child_path = f"{path}.{key}" if path else key
        if _is_forbidden_key(key):
            hits.append(child_path)
        hits.extend(_find_forbidden_accuracy_keys(value, child_path))
    return hits


def _find_forbidden_accuracy_keys(node: Any, path: str = "") -> list[str]:
    """Return any keys containing 'accuracy' or 'correct' outside accuracy_trap_context."""
    if isinstance(node, dict):
        return _scan_dict_for_forbidden_keys(node, path)
    if isinstance(node, list):
        hits: list[str] = []
        for idx, item in enumerate(node):
            hits.extend(_find_forbidden_accuracy_keys(item, f"{path}[{idx}]"))
        return hits
    return []


def test_train_writes_completed_run_summary_without_headline_accuracy(
    tmp_path, monkeypatch
):
    """Completed runs persist run_summary.json with provenance, best epoch, and trap-only accuracy."""
    trainer = _make_trainer(tmp_path, epochs=2, seed=42, comment="summary_check")
    _stub_dataloaders(trainer, monkeypatch)

    val_sequence = [
        _make_metrics(f1=0.35, recall=0.5, precision=0.27),
        _make_metrics(f1=0.62, recall=0.75, precision=0.53),
    ]
    monkeypatch.setattr(trainer, "train_epoch", lambda _e, _dl: _make_metrics())
    monkeypatch.setattr(trainer, "validate_epoch", lambda e, _dl: val_sequence[e - 1])

    trainer.train()

    summary_path = trainer.run_dir / "run_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["schema_version"] == 1
    assert summary["kind"] == "classifier_training_run"
    assert summary["status"] == "completed"
    assert summary["seed"] == 42
    assert summary["config"]["seed"] == 42
    assert "commit" in summary["git"] and isinstance(summary["git"]["commit"], str)
    assert summary["best"]["epoch"] == 2
    assert summary["best"]["score"] == pytest.approx(0.62)
    assert summary["best"]["checkpoint"] == "checkpoints/best.pt"
    assert len(summary["epochs"]) == 2
    assert summary["epochs"][1]["val"]["accuracy_trap_context"]["accuracy_pct"] == 91.0
    assert _find_forbidden_accuracy_keys(summary) == []


def test_train_writes_failed_status_when_epoch_raises(tmp_path, monkeypatch):
    """Exceptions during training still record status='failed' in run_summary.json."""
    trainer = _make_trainer(tmp_path, epochs=3, seed=1)
    _stub_dataloaders(trainer, monkeypatch)

    def _fail_epoch2(epoch: int, _dl):
        if epoch == 2:
            raise RuntimeError("simulated crash")
        return _make_metrics()

    monkeypatch.setattr(trainer, "train_epoch", _fail_epoch2)
    monkeypatch.setattr(trainer, "validate_epoch", lambda _e, _dl: _make_metrics())

    with pytest.raises(RuntimeError, match="simulated crash"):
        trainer.train()

    summary = json.loads((trainer.run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert len(summary["epochs"]) == 1
    assert summary["best"]["epoch"] == 1


def test_seed_controls_initial_model_weights_and_validates_bounds(tmp_path):
    """Equal seeds initialize identical weights; distinct seeds diverge; negative seeds fail."""
    t1 = _make_trainer(tmp_path / "r1", seed=123)
    t2 = _make_trainer(tmp_path / "r2", seed=123)
    t3 = _make_trainer(tmp_path / "r3", seed=456)

    for key, tensor_a in t1.model.state_dict().items():
        assert torch.equal(tensor_a, t2.model.state_dict()[key])

    any_diff = any(
        not torch.equal(t1.model.state_dict()[k], t3.model.state_dict()[k])
        for k in t1.model.state_dict()
    )
    assert any_diff

    assert TrainingConfig.from_cli(["--seed", "17"]).seed == 17
    assert TrainingConfig.from_cli([]).seed is None

    with pytest.raises(ValueError, match="seed"):
        TrainingConfig(seed=-1)
    with pytest.raises(ValueError, match="seed"):
        TrainingConfig(seed=True)  # type: ignore[arg-type]
