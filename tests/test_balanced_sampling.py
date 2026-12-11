"""CPU unit tests for class-balanced LunaDataset sampling and trainer wiring."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

import pulmonary_cad.data.datasets as datasets_mod
import pulmonary_cad.training.classifier as classifier_mod
from pulmonary_cad.data.datasets import CandidateInfoTuple, LunaDataset
from pulmonary_cad.training import TrainingConfig, compute_classification_metrics


def _imbalanced_candidates() -> list[CandidateInfoTuple]:
    """Return 2 positives and 6 negatives in one series, sorted like the CSV loader."""
    candidates = [
        CandidateInfoTuple(True, 10.0, "uid_a", (0.0, 0.0, 0.0)),
        CandidateInfoTuple(True, 6.0, "uid_a", (1.0, 0.0, 0.0)),
    ] + [
        CandidateInfoTuple(False, 0.0, "uid_a", (float(i), 5.0, 5.0))
        for i in range(6)
    ]
    candidates.sort(reverse=True)
    return candidates


@pytest.fixture
def fake_candidates(monkeypatch):
    """Patch the candidate index with a small imbalanced fixture."""
    monkeypatch.setattr(datasets_mod, "getCandidateInfoList", _imbalanced_candidates)


def test_unbalanced_dataset_keeps_natural_length_and_order(fake_candidates):
    """ratio_int=0 preserves the original indexing and length."""
    ds = LunaDataset()
    assert len(ds) == 8
    assert [ds._candidate_at(i) for i in range(8)] == _imbalanced_candidates()
    assert len(ds.pos_list) == 2
    assert len(ds.neg_list) == 6


def test_balanced_indexing_interleaves_and_wraps(fake_candidates):
    """Index groups are 1 positive then ratio_int negatives, wrapping both pools."""
    ds = LunaDataset(ratio_int=2, epoch_size=30)
    assert len(ds) == 30

    labels = [ds._candidate_at(i).isNodule_bool for i in range(len(ds))]
    assert labels[:6] == [True, False, False, True, False, False]
    assert sum(labels) == 10

    assert ds._candidate_at(0) == ds.pos_list[0]
    assert ds._candidate_at(3) == ds.pos_list[1]
    assert ds._candidate_at(6) == ds.pos_list[0]
    assert [ds._candidate_at(i) for i in (1, 2, 4, 5, 7, 8)] == ds.neg_list
    assert ds._candidate_at(10) == ds.neg_list[0]


def test_shuffle_samples_permutes_pools_only_when_balanced(fake_candidates):
    """shuffleSamples reorders balanced pools and is a no-op for unbalanced datasets."""
    balanced = LunaDataset(ratio_int=1, epoch_size=4)
    original_neg = list(balanced.neg_list)
    seen_orders = set()
    for seed in range(20):
        datasets_mod.random.seed(seed)
        balanced.shuffleSamples()
        assert sorted(balanced.neg_list) == sorted(original_neg)
        seen_orders.add(tuple(balanced.neg_list))
    assert len(seen_orders) > 1

    unbalanced = LunaDataset()
    before = list(unbalanced.neg_list)
    unbalanced.shuffleSamples()
    assert unbalanced.neg_list == before


def test_balanced_getitem_labels_follow_interleaving(fake_candidates, monkeypatch):
    """__getitem__ returns one-hot labels matching the balanced index pattern."""

    def fake_raw_candidate(series_uid, center_xyz, width_irc):
        return np.zeros(tuple(width_irc), dtype=np.float32), (16, 24, 24)

    monkeypatch.setattr(datasets_mod, "getCtRawCandidate", fake_raw_candidate)
    ds = LunaDataset(ratio_int=3, epoch_size=8)

    pos_flags = [int(ds[i][1][1]) for i in range(len(ds))]
    assert pos_flags == [1, 0, 0, 0, 1, 0, 0, 0]
    candidate_t, _label, series_uid, center_t = ds[0]
    assert candidate_t.shape == (1, 32, 48, 48)
    assert series_uid == "uid_a"
    assert center_t.tolist() == [16, 24, 24]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ratio_int": -1},
        {"ratio_int": 1, "epoch_size": 0},
    ],
)
def test_balanced_dataset_rejects_invalid_settings(fake_candidates, kwargs):
    """Negative ratios and non-positive balanced epoch sizes raise ValueError."""
    with pytest.raises(ValueError):
        LunaDataset(**kwargs)


def test_balanced_dataset_requires_both_classes(monkeypatch):
    """Balancing a split without positives raises a clear ValueError."""
    monkeypatch.setattr(
        datasets_mod,
        "getCandidateInfoList",
        lambda: [c for c in _imbalanced_candidates() if not c.isNodule_bool],
    )
    with pytest.raises(ValueError, match="both classes"):
        LunaDataset(ratio_int=1)
    assert len(LunaDataset()) == 6


def test_trainer_balances_only_training_split(tmp_path, monkeypatch):
    """Balanced configs pass ratio/epoch size to the training dataset only."""
    dataset_calls: list[dict] = []

    def fake_luna_dataset(**kwargs):
        dataset_calls.append(kwargs)
        return TensorDataset(torch.randn(4, 1, 32, 48, 48), torch.zeros(4, 2, dtype=torch.long))

    monkeypatch.setattr(classifier_mod, "LunaDataset", fake_luna_dataset)
    cfg = TrainingConfig(
        batch_size=2,
        num_workers=0,
        val_stride=5,
        balance_ratio=1,
        epoch_size=1000,
        runs_dir=tmp_path,
    )
    trainer = classifier_mod.NoduleClassifierTrainer(cfg, device=torch.device("cpu"))
    trainer.init_train_dataloader()
    trainer.init_val_dataloader()

    assert dataset_calls == [
        {"val_stride": 5, "isValSet_bool": False, "ratio_int": 1, "epoch_size": 1000},
        {"val_stride": 5, "isValSet_bool": True},
    ]

    trainer.config.num_workers = 2
    assert trainer.init_train_dataloader().persistent_workers is False
    assert trainer.init_val_dataloader().persistent_workers is True


class _CountingShuffleDataset(Dataset):
    """Tiny 4-tuple dataset that records shuffleSamples() calls."""

    def __init__(self) -> None:
        self.shuffle_calls = 0

    def shuffleSamples(self) -> None:
        self.shuffle_calls += 1

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int):
        return (
            torch.zeros(1, 32, 48, 48),
            torch.tensor([1 - index, index], dtype=torch.long),
            "uid",
            torch.tensor([16, 24, 24]),
        )


def test_train_reshuffles_balanced_dataset_every_epoch(tmp_path, monkeypatch):
    """train() calls shuffleSamples() on the training dataset once per epoch."""
    cfg = TrainingConfig(
        epochs=3,
        num_workers=0,
        conv_channels=4,
        runs_dir=tmp_path,
        use_amp=False,
        enable_tensorboard=False,
        save_checkpoints=False,
    )
    trainer = classifier_mod.NoduleClassifierTrainer(cfg, device=torch.device("cpu"))
    train_ds = _CountingShuffleDataset()
    monkeypatch.setattr(trainer, "init_train_dataloader", lambda: DataLoader(train_ds))
    monkeypatch.setattr(
        trainer, "init_val_dataloader", lambda: DataLoader(_CountingShuffleDataset())
    )
    metrics = compute_classification_metrics(
        torch.tensor([0, 1]), torch.tensor([0.2, 0.8]), torch.tensor([0.1, 0.1])
    )
    monkeypatch.setattr(trainer, "train_epoch", lambda _e, _dl: metrics)
    monkeypatch.setattr(trainer, "validate_epoch", lambda _e, _dl: metrics)

    trainer.train()

    assert train_ds.shuffle_calls == 3


def test_training_config_balancing_defaults_validation_and_cli(tmp_path, monkeypatch):
    """balance_ratio/epoch_size default off, reject invalid values, and parse from CLI."""
    monkeypatch.setenv("LUNA_RUNS_DIR", str(tmp_path))
    default_cfg = TrainingConfig()
    assert default_cfg.balance_ratio == 0
    assert default_cfg.epoch_size == 200_000

    with pytest.raises(ValueError):
        TrainingConfig(balance_ratio=-1)
    with pytest.raises(ValueError):
        TrainingConfig(epoch_size=0)

    cli_cfg = TrainingConfig.from_cli(["--balance-ratio", "2", "--epoch-size", "5000"])
    assert cli_cfg == TrainingConfig(balance_ratio=2, epoch_size=5000)
