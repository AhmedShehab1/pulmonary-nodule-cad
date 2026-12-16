"""CPU tests for the segmentation config and trainer (task S4). Made-up data, no LUNA16."""

from __future__ import annotations

import json

import pytest
import torch
from torch.utils.data import Dataset

from pulmonary_cad.training.seg_config import SegTrainingConfig
from pulmonary_cad.training.segmentation import SegmentationTrainer

SIZE = 32  # must be divisible by 16 for the U-Net


class _ToySegDataset(Dataset):
    """Items shaped like ``LunaSegmentationDataset``: (image, mask, series_uid, slice_ndx).

    Even items have a bright square "nodule" with a matching mask; odd items are empty.
    """

    def __init__(self, count: int = 8) -> None:
        gen = torch.Generator().manual_seed(0)
        self.items = []
        for i in range(count):
            image = torch.full((7, SIZE, SIZE), -800.0) + 20 * torch.randn(7, SIZE, SIZE, generator=gen)
            mask = torch.zeros(1, SIZE, SIZE)
            if i % 2 == 0:
                r, c = 4 + 2 * i, 6 + i
                image[:, r : r + 8, c : c + 8] = 50.0
                mask[:, r : r + 8, c : c + 8] = 1.0
            self.items.append((image, mask, f"toy_{i}", i))
        self.shuffle_calls = 0

    def shuffleSamples(self) -> None:
        self.shuffle_calls += 1

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, ndx: int):
        return self.items[ndx]


def _toy_trainer(tmp_path, **overrides) -> SegmentationTrainer:
    settings = dict(
        epochs=2,
        batch_size=4,
        num_workers=0,
        learning_rate=1e-2,
        base_channels=4,
        amp=False,
        runs_dir=str(tmp_path),
        comment="toy",
    )
    settings.update(overrides)
    ds = _ToySegDataset()
    return SegmentationTrainer(SegTrainingConfig(**settings), train_ds=ds, val_ds=ds)


def test_model_memorises_a_tiny_dataset(tmp_path):
    """The loss on 8 fixed samples must drop clearly: the loop really learns."""
    trainer = _toy_trainer(tmp_path)
    first = trainer.run_epoch(trainer.train_ds, train=True).loss
    for _ in range(25):
        last = trainer.run_epoch(trainer.train_ds, train=True).loss
    assert last < 0.8 * first


def test_train_saves_checkpoints_tensorboard_and_summary(tmp_path):
    trainer = _toy_trainer(tmp_path)
    history = trainer.train()

    assert [h["epoch"] for h in history] == [1, 2]
    assert trainer.train_ds.shuffle_calls == 2
    for name in ("last.pt", "best.pt", "run_summary.json"):
        assert (trainer.run_dir / name).is_file()
    assert any((trainer.run_dir / "tb" / "trn").iterdir())
    assert trainer.run_dir.parent == tmp_path / "segmentation"

    summary = json.loads((trainer.run_dir / "run_summary.json").read_text())
    assert summary["kind"] == "segmentation_training_run"
    assert summary["best_epoch"] in (1, 2)

    checkpoint = torch.load(trainer.run_dir / "best.pt", map_location="cpu", weights_only=False)
    assert checkpoint["config"]["base_channels"] == 4
    assert "seg/dice" in checkpoint["val_metrics"]


def test_validation_does_not_change_the_weights(tmp_path):
    trainer = _toy_trainer(tmp_path)
    before = [p.detach().clone() for p in trainer.model.parameters()]
    trainer.run_epoch(trainer.val_ds, train=False)
    after = list(trainer.model.parameters())
    assert all(torch.equal(b, a) for b, a in zip(before, after))


@pytest.mark.parametrize(
    "overrides",
    [
        {"epochs": 0},
        {"batch_size": -1},
        {"learning_rate": 0.0},
        {"threshold": 1.5},
        {"checkpoint_metric": "f1"},
        {"dice_eps": -1.0},
    ],
)
def test_config_rejects_bad_settings(overrides):
    with pytest.raises(ValueError):
        SegTrainingConfig(**overrides)
