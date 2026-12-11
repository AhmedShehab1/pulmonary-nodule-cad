"""CPU unit tests for TensorBoard logging, atomic checkpoints, and cache warming."""

from __future__ import annotations

import logging
import math
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader, Dataset

import pulmonary_cad.data as data_pkg
import pulmonary_cad.data.datasets as datasets_mod
import pulmonary_cad.data.prepcache as prepcache_mod
from pulmonary_cad.data.datasets import CandidateInfoTuple, LunaDataset
from pulmonary_cad.data.prepcache import warm_candidate_cache
from pulmonary_cad.training import (
    EpochMetrics,
    EpochPredictions,
    NoduleClassifierTrainer,
    TrainingConfig,
)
from pulmonary_cad.utils.logging import PACKAGE_LOGGER_NAME


class _DummyPatchDataset(Dataset):
    """Minimal in-memory Dataset matching LunaDataset's 4-tuple output."""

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


def _make_trainer(
    tmp_path: Path,
    *,
    seed: int = 0,
    **config_overrides: Any,
) -> NoduleClassifierTrainer:
    """Create a small CPU trainer rooted under ``tmp_path``."""
    torch.manual_seed(seed)
    defaults: dict[str, Any] = {
        "epochs": 2,
        "batch_size": 4,
        "num_workers": 0,
        "conv_channels": 4,
        "runs_dir": tmp_path,
        "use_amp": False,
        "enable_tensorboard": True,
        "save_checkpoints": True,
    }
    defaults.update(config_overrides)
    return NoduleClassifierTrainer(TrainingConfig(**defaults), device=torch.device("cpu"))


def _make_metrics(**overrides: float | int) -> EpochMetrics:
    """Build an ``EpochMetrics`` fixture for TensorBoard and checkpoint tests."""
    defaults: dict[str, float | int] = {
        "loss_all": 0.5,
        "loss_neg": 0.4,
        "loss_pos": 0.8,
        "correct_all": 80.0,
        "correct_neg": 90.0,
        "correct_pos": 50.0,
        "neg_correct": 9,
        "neg_count": 10,
        "pos_correct": 1,
        "pos_count": 2,
    }
    defaults.update(overrides)
    return EpochMetrics(**defaults)  # type: ignore[arg-type]


def _stub_dataloaders(trainer: NoduleClassifierTrainer, monkeypatch) -> None:
    """Attach lightweight dummy DataLoaders to ``trainer`` for mocked train() tests."""
    monkeypatch.setattr(
        trainer,
        "init_train_dataloader",
        lambda: DataLoader(_DummyPatchDataset(4), batch_size=4),
    )
    monkeypatch.setattr(
        trainer,
        "init_val_dataloader",
        lambda: DataLoader(_DummyPatchDataset(2), batch_size=2),
    )


def _fake_candidates() -> list[CandidateInfoTuple]:
    """Return descending candidate metadata spanning two series."""
    return [
        CandidateInfoTuple(True, 14.0, "uid_b", (1.0, 2.0, 3.0)),
        CandidateInfoTuple(True, 8.0, "uid_a", (5.0, 1.0, 1.0)),
        CandidateInfoTuple(False, 0.0, "uid_b", (0.5, 0.5, 0.5)),
        CandidateInfoTuple(False, 0.0, "uid_a", (2.0, 2.0, 2.0)),
        CandidateInfoTuple(False, 0.0, "uid_b", (3.0, 1.0, 1.0)),
        CandidateInfoTuple(False, 0.0, "uid_a", (4.0, 4.0, 4.0)),
    ]


def test_tensorboard_writers_are_lazy_and_write_events(tmp_path):
    """Writers initialize only on log_metrics() and emit event files under tb/trn."""
    trainer = _make_trainer(tmp_path)
    assert trainer.trn_writer is None
    assert trainer.val_writer is None
    assert list(tmp_path.rglob("*")) == []

    trainer.total_training_samples = 16
    trainer.log_metrics(1, "trn", _make_metrics())
    assert trainer.trn_writer is not None
    assert trainer.val_writer is not None
    assert (trainer.run_dir / "tb" / "val").is_dir()

    trainer.close_writers()
    assert trainer.trn_writer is None
    assert trainer.val_writer is None

    trn_events = list((trainer.run_dir / "tb" / "trn").glob("events.out.tfevents.*"))
    assert len(trn_events) == 1


def test_tensorboard_disabled_and_invalid_split(tmp_path):
    """enable_tensorboard=False skips writer creation and invalid splits raise ValueError."""
    disabled = _make_trainer(tmp_path / "disabled", enable_tensorboard=False)
    disabled.log_metrics(1, "trn", _make_metrics())
    assert disabled.trn_writer is None
    assert disabled.val_writer is None
    assert not disabled.run_dir.exists()

    enabled = _make_trainer(tmp_path / "enabled", enable_tensorboard=True)
    with pytest.raises(ValueError, match="Unknown metric split"):
        enabled.log_metrics(1, "test", _make_metrics())
    assert enabled.trn_writer is None
    assert enabled.val_writer is None


def test_tensorboard_skips_nan_metrics_and_uses_sample_step(tmp_path):
    """NaN scalars are omitted from TensorBoard events while finite tags record cleanly."""
    trainer = _make_trainer(tmp_path)
    trainer.total_training_samples = 42
    nan_metrics = _make_metrics(loss_pos=math.nan, correct_pos=math.nan)

    trainer.log_metrics(1, "val", nan_metrics)
    trainer.close_writers()

    val_dir = trainer.run_dir / "tb" / "val"
    assert len(list(val_dir.glob("events.out.tfevents.*"))) == 1

    acc = EventAccumulator(str(val_dir))
    acc.Reload()
    tags = set(acc.Tags()["scalars"])
    assert tags == {"loss/all", "loss/neg", "correct/all", "correct/neg"}
    for tag in tags:
        events = acc.Scalars(tag)
        assert len(events) == 1
        assert events[0].step == 42


def _load_tb_events(trainer: NoduleClassifierTrainer, split: str) -> EventAccumulator:
    """Reload TensorBoard events recorded under ``run_dir/tb/<split>``."""
    acc = EventAccumulator(str(trainer.run_dir / "tb" / split))
    acc.Reload()
    return acc


def test_tensorboard_logs_pr_curve_and_split_histograms(tmp_path):
    """log_metrics writes pr/curve and split probability histograms at sample step."""
    trainer = _make_trainer(tmp_path)
    trainer.total_training_samples = 32
    preds = EpochPredictions(
        labels=torch.tensor([0, 1, 0, 1]),
        pos_probs=torch.tensor([0.2, 0.8, 0.4, 0.6]),
    )

    trainer.log_metrics(1, "val", _make_metrics(), predictions=preds)
    trainer.close_writers()

    acc = _load_tb_events(trainer, "val")
    assert {"prob/pos", "prob/neg"} <= set(acc.Tags()["histograms"])
    assert "pr/curve" in acc.Tags()["tensors"]
    assert acc.Histograms("prob/pos")[0].step == 32
    assert acc.Histograms("prob/neg")[0].step == 32
    assert acc.Tensors("pr/curve")[0].step == 32


@pytest.mark.parametrize(
    ("labels", "expected_present", "expected_absent"),
    [
        ([0, 0, 0], "prob/neg", "prob/pos"),
        ([1, 1, 1], "prob/pos", "prob/neg"),
    ],
)
def test_tensorboard_skips_empty_class_distributions_without_warnings(
    tmp_path,
    labels: list[int],
    expected_present: str,
    expected_absent: str,
):
    """Single-class predictions omit pr/curve and the empty class histogram cleanly."""
    trainer = _make_trainer(tmp_path)
    trainer.total_training_samples = 16
    preds = EpochPredictions(
        labels=torch.tensor(labels),
        pos_probs=torch.tensor([0.2, 0.5, 0.8]),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trainer.log_metrics(1, "val", _make_metrics(), predictions=preds)
    trainer.close_writers()

    acc = _load_tb_events(trainer, "val")
    assert expected_present in acc.Tags()["histograms"]
    assert expected_absent not in acc.Tags()["histograms"]
    assert "pr/curve" not in acc.Tags()["tensors"]


def test_checkpoint_roundtrip_weights_only_and_atomic(tmp_path):
    """Checkpoints save atomically, reload with weights_only=True, and restore state."""
    trainer_a = _make_trainer(tmp_path / "run_a", seed=7)
    x = torch.randn(2, 1, 32, 48, 48)
    logits, _ = trainer_a.model(x)
    logits.sum().backward()
    trainer_a.optimizer.step()
    trainer_a.optimizer.zero_grad(set_to_none=True)
    trainer_a.total_training_samples = 37

    ckpt_path = tmp_path / "ckpts" / "best.pt"
    saved_path = trainer_a.save_checkpoint(
        ckpt_path,
        epoch=2,
        val_metrics=_make_metrics(loss_pos=math.nan, correct_pos=math.nan),
    )

    assert saved_path == ckpt_path
    assert ckpt_path.is_file()
    assert not ckpt_path.with_suffix(".pt.tmp").exists()

    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert isinstance(raw_ckpt["config"]["runs_dir"], str)
    assert raw_ckpt["epoch"] == 2
    assert raw_ckpt["total_training_samples"] == 37

    trainer_b = _make_trainer(tmp_path / "run_b", seed=99)
    with torch.no_grad():
        for param in trainer_b.model.parameters():
            param.zero_()

    loaded = trainer_b.load_checkpoint(ckpt_path)
    assert loaded["epoch"] == 2
    assert trainer_b.total_training_samples == 37
    for param_a, param_b in zip(
        trainer_a.model.parameters(), trainer_b.model.parameters()
    ):
        assert torch.equal(param_a, param_b)
    assert len(trainer_b.optimizer.state) > 0

    trainer_c = _make_trainer(tmp_path / "run_c", seed=123)
    trainer_c.load_checkpoint(ckpt_path, load_optimizer=False)
    assert trainer_c.total_training_samples == 37
    assert len(trainer_c.optimizer.state) == 0


def test_train_selects_best_vs_last_checkpoints(tmp_path, monkeypatch):
    """train() keeps best.pt at lowest finite validation loss and updates last.pt."""
    trainer = _make_trainer(
        tmp_path / "best_vs_last", epochs=3, checkpoint_metric="loss"
    )
    val_losses = iter([0.30, 0.75, math.nan])

    _stub_dataloaders(trainer, monkeypatch)
    monkeypatch.setattr(
        trainer,
        "train_epoch",
        lambda epoch, _dl: _make_metrics(loss_all=0.4 / epoch),
    )
    monkeypatch.setattr(
        trainer,
        "validate_epoch",
        lambda _epoch, _dl: _make_metrics(loss_all=next(val_losses)),
    )

    history = trainer.train()
    assert len(history) == 3
    assert trainer.trn_writer is None
    assert trainer.val_writer is None

    best_ckpt = torch.load(
        trainer.run_dir / "checkpoints" / "best.pt",
        map_location="cpu",
        weights_only=True,
    )
    last_ckpt = torch.load(
        trainer.run_dir / "checkpoints" / "last.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert best_ckpt["epoch"] == 1
    assert best_ckpt["val_metrics"]["loss/all"] == pytest.approx(0.30)
    assert last_ckpt["epoch"] == 3


def test_train_selects_best_checkpoint_by_f1_by_default(tmp_path, monkeypatch):
    """Default checkpoint_metric='f1' keeps the highest finite F1, ignoring NaN epochs."""
    trainer = _make_trainer(tmp_path / "best_f1", epochs=4)
    assert trainer.config.checkpoint_metric == "f1"
    val_f1s = iter([0.20, 0.55, math.nan, 0.40])

    _stub_dataloaders(trainer, monkeypatch)
    monkeypatch.setattr(trainer, "train_epoch", lambda _e, _dl: _make_metrics())
    monkeypatch.setattr(
        trainer,
        "validate_epoch",
        lambda _e, _dl: _make_metrics(loss_all=0.1, f1=next(val_f1s)),
    )

    trainer.train()

    best_ckpt = torch.load(
        trainer.run_dir / "checkpoints" / "best.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert best_ckpt["epoch"] == 2
    assert best_ckpt["val_metrics"]["pr/f1"] == pytest.approx(0.55)
    assert trainer.best_val_score == pytest.approx(0.55)


def test_train_closes_writers_on_error_and_respects_save_flag(tmp_path, monkeypatch):
    """train() closes writers on failure and honors save_checkpoints=False."""
    failing = _make_trainer(tmp_path / "failing", epochs=2)
    _stub_dataloaders(failing, monkeypatch)

    def _fail_on_epoch(epoch: int, _dl):
        if epoch == 2:
            raise RuntimeError("boom")
        return _make_metrics()

    monkeypatch.setattr(failing, "train_epoch", _fail_on_epoch)
    monkeypatch.setattr(failing, "validate_epoch", lambda _e, _dl: _make_metrics())

    with pytest.raises(RuntimeError, match="boom"):
        failing.train()
    assert failing.trn_writer is None
    assert failing.val_writer is None

    no_ckpt = _make_trainer(tmp_path / "no_ckpt", epochs=1, save_checkpoints=False)
    _stub_dataloaders(no_ckpt, monkeypatch)
    monkeypatch.setattr(no_ckpt, "train_epoch", lambda _e, _dl: _make_metrics())
    monkeypatch.setattr(no_ckpt, "validate_epoch", lambda _e, _dl: _make_metrics())
    no_ckpt.train()
    assert not (no_ckpt.run_dir / "checkpoints").exists()


def test_warm_candidate_cache_uses_series_order_and_shuffle_false(monkeypatch):
    """warm_candidate_cache requests series_uid ordering, shuffle=False, and returns count."""
    dataset_calls: list[dict[str, object]] = []
    loader_calls: list[dict[str, object]] = []
    real_dataloader = prepcache_mod.DataLoader

    def fake_dataset(*, sortby_str: str = "label_and_size"):
        dataset_calls.append({"sortby_str": sortby_str})
        return _DummyPatchDataset(7)

    def spy_dataloader(dataset, **kwargs):
        loader_calls.append(kwargs)
        return real_dataloader(dataset, **kwargs)

    monkeypatch.setattr(prepcache_mod, "LunaDataset", fake_dataset)
    monkeypatch.setattr(prepcache_mod, "DataLoader", spy_dataloader)

    count = warm_candidate_cache(batch_size=3, num_workers=0)

    assert count == 7
    assert dataset_calls == [{"sortby_str": "series_uid"}]
    assert loader_calls == [{"batch_size": 3, "num_workers": 0, "shuffle": False}]
    assert data_pkg.warm_candidate_cache is warm_candidate_cache

    with pytest.raises(ValueError, match="batch_size"):
        warm_candidate_cache(batch_size=0)
    with pytest.raises(ValueError, match="num_workers"):
        warm_candidate_cache(num_workers=-1)


def test_luna_dataset_sortby_modes_and_split_invariance(monkeypatch):
    """LunaDataset supports label_and_size, series_uid, and random sorting post-split."""
    monkeypatch.setattr(datasets_mod, "getCandidateInfoList", _fake_candidates)

    default_ds = LunaDataset()
    series_ds = LunaDataset(sortby_str="series_uid")
    random_ds = LunaDataset(sortby_str="random")

    assert default_ds.candidateInfo_list == _fake_candidates()
    expected_series = sorted(
        _fake_candidates(),
        key=lambda c: (c.series_uid, c.center_xyz),
    )
    assert series_ds.candidateInfo_list == expected_series
    assert sorted(random_ds.candidateInfo_list) == sorted(_fake_candidates())

    trn_default = LunaDataset(val_stride=2, isValSet_bool=False, sortby_str="label_and_size")
    val_default = LunaDataset(val_stride=2, isValSet_bool=True, sortby_str="label_and_size")
    trn_series = LunaDataset(val_stride=2, isValSet_bool=False, sortby_str="series_uid")
    val_series = LunaDataset(val_stride=2, isValSet_bool=True, sortby_str="series_uid")

    assert set(trn_series.candidateInfo_list) == set(trn_default.candidateInfo_list)
    assert set(val_series.candidateInfo_list) == set(val_default.candidateInfo_list)
    assert set(trn_series.candidateInfo_list).isdisjoint(set(val_series.candidateInfo_list))

    with pytest.raises(ValueError, match="Unknown sortby_str"):
        LunaDataset(sortby_str="invalid_mode")


def _multi_series_candidates() -> list[CandidateInfoTuple]:
    """Return label/size-sorted candidates spanning five series, several per series."""
    candidates = [
        CandidateInfoTuple(is_nodule, diameter, f"uid_{s}", (float(s), float(i), 0.0))
        for s in range(5)
        for i, (is_nodule, diameter) in enumerate(
            [(True, 6.0 + s), (False, 0.0), (False, 0.0), (False, 0.0)]
        )
    ]
    candidates.sort(reverse=True)
    return candidates


def test_luna_dataset_split_is_patient_level(monkeypatch):
    """Every series lands wholly in train or validation, chosen by stride over sorted UIDs."""
    monkeypatch.setattr(datasets_mod, "getCandidateInfoList", _multi_series_candidates)

    trn_ds = LunaDataset(val_stride=2, isValSet_bool=False)
    val_ds = LunaDataset(val_stride=2, isValSet_bool=True)

    trn_series = {c.series_uid for c in trn_ds.candidateInfo_list}
    val_series = {c.series_uid for c in val_ds.candidateInfo_list}
    assert val_series == {"uid_0", "uid_2", "uid_4"}
    assert trn_series == {"uid_1", "uid_3"}
    assert trn_series.isdisjoint(val_series)
    assert len(trn_ds) + len(val_ds) == len(_multi_series_candidates())
    assert len(val_ds) == 12
    assert sum(c.isNodule_bool for c in val_ds.candidateInfo_list) == 3

    assert val_ds.candidateInfo_list == [
        c for c in _multi_series_candidates() if c.series_uid in val_series
    ]


def test_prepcache_cli_and_module_entrypoint(monkeypatch):
    """prepcache CLI forwards flags cleanly and imports without runpy warnings."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    orig_handlers = list(logger.handlers)
    orig_level = logger.level
    orig_propagate = logger.propagate
    recorded: list[tuple[int, int]] = []
    monkeypatch.setattr(
        prepcache_mod,
        "warm_candidate_cache",
        lambda *, batch_size, num_workers: recorded.append((batch_size, num_workers)) or 5,
    )

    try:
        assert prepcache_mod.main(["--batch-size", "16", "--num-workers", "2"]) == 5
        assert prepcache_mod.cli(["--batch-size", "8", "--num-workers", "0"]) == 0
        assert recorded == [(16, 2), (8, 0)]
    finally:
        for handler in list(logger.handlers):
            if handler not in orig_handlers:
                logger.removeHandler(handler)
                handler.close()
        logger.setLevel(orig_level)
        logger.propagate = orig_propagate

    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning:runpy",
            "-m",
            "pulmonary_cad.data.prepcache",
            "--help",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--batch-size" in result.stdout
    assert "--num-workers" in result.stdout
