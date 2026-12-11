"""CPU unit tests for 3D candidate augmentation and its dataset/trainer/CLI wiring."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

import pulmonary_cad.data.datasets as datasets_mod
import pulmonary_cad.training.classifier as classifier_mod
from pulmonary_cad.data.augmentation import (
    AugmentationConfig,
    _transverse_rotation,
    apply_affine,
    augment_candidate,
    build_affine_transform,
)
from pulmonary_cad.data.datasets import CandidateInfoTuple, LunaDataset
from pulmonary_cad.training import TrainingConfig

CROP_SHAPE = (1, 32, 48, 48)


def _random_crop(seed: int = 0) -> torch.Tensor:
    """Return a reproducible random ``(1, 32, 48, 48)`` float32 crop."""
    return torch.randn(CROP_SHAPE, generator=torch.Generator().manual_seed(seed))


def test_augmentation_config_validation_and_enabled():
    """Out-of-range magnitudes raise ValueError and ``enabled`` reflects any active option."""
    assert AugmentationConfig().enabled is False
    assert AugmentationConfig(flip=True).enabled is True
    assert AugmentationConfig(noise=5.0).enabled is True
    for kwargs in (
        {"offset": -0.1},
        {"offset": 1.0},
        {"scale": 1.5},
        {"scale": math.nan},
        {"noise": -1.0},
        {"noise": math.inf},
    ):
        with pytest.raises(ValueError):
            AugmentationConfig(**kwargs)


def test_identity_transform_reproduces_input():
    """Resampling through the identity transform returns the original crop."""
    crop = _random_crop()
    out = apply_affine(crop, torch.eye(4))
    assert out.shape == CROP_SHAPE
    assert torch.allclose(out, crop, atol=1e-5)


@pytest.mark.parametrize(("axis", "dim"), [(0, -1), (1, -2), (2, -3)])
def test_axis_flip_matches_torch_flip(axis: int, dim: int):
    """Negating transform axis x/y/z mirrors the column/row/index dimension."""
    crop = _random_crop(1)
    transform_t = torch.eye(4)
    transform_t[axis, axis] = -1.0
    assert torch.allclose(apply_affine(crop, transform_t), torch.flip(crop, dims=[dim]), atol=1e-5)


def test_rotation_is_in_transverse_plane():
    """A 90-degree rotation turns each slice in the row/column plane and keeps slices apart."""
    crop = _random_crop(2)
    rotated = apply_affine(crop, _transverse_rotation(math.pi / 2))
    assert torch.allclose(rotated, torch.rot90(crop, k=1, dims=(-2, -1)), atol=1e-4)


def test_apply_affine_rejects_bad_shapes():
    """Inputs that are not a single-channel 3D crop raise ValueError."""
    with pytest.raises(ValueError):
        apply_affine(torch.zeros(32, 48, 48), torch.eye(4))
    with pytest.raises(ValueError):
        apply_affine(torch.zeros(2, 32, 48, 48), torch.eye(4))


def test_build_affine_transform_respects_bounds():
    """Sampled offsets and scales stay inside the configured ranges."""
    config = AugmentationConfig(offset=0.1, scale=0.2)
    generator = torch.Generator().manual_seed(0)
    for _ in range(50):
        transform_t = build_affine_transform(config, generator)
        assert torch.all(transform_t[:3, 3].abs() <= 0.1)
        diag = torch.diagonal(transform_t)[:3]
        assert torch.all((diag >= 0.8) & (diag <= 1.2))
        assert torch.equal(transform_t[3], torch.tensor([0.0, 0.0, 0.0, 1.0]))


def test_augment_candidate_disabled_is_passthrough():
    """A disabled config returns the input tensor unchanged."""
    crop = _random_crop()
    assert augment_candidate(crop, AugmentationConfig()) is crop


def test_augment_candidate_is_seeded_shape_preserving_and_range_bounded():
    """Spatial augmentation keeps shape, is reproducible per seed, and never extrapolates."""
    crop = _random_crop(3)
    config = AugmentationConfig(flip=True, offset=0.1, scale=0.2, rotate=True)

    out_a = augment_candidate(crop, config, torch.Generator().manual_seed(7))
    out_b = augment_candidate(crop, config, torch.Generator().manual_seed(7))
    out_c = augment_candidate(crop, config, torch.Generator().manual_seed(8))

    assert out_a.shape == CROP_SHAPE
    assert out_a.dtype == torch.float32
    assert torch.equal(out_a, out_b)
    assert not torch.allclose(out_a, out_c)
    assert out_a.min() >= crop.min() - 1e-5
    assert out_a.max() <= crop.max() + 1e-5


def test_noise_only_adds_expected_spread():
    """Noise-only augmentation adds zero-mean noise with the configured standard deviation."""
    crop = torch.zeros(CROP_SHAPE)
    out = augment_candidate(
        crop, AugmentationConfig(noise=25.0), torch.Generator().manual_seed(0)
    )
    assert out.mean().abs().item() < 1.0
    assert out.std().item() == pytest.approx(25.0, rel=0.05)


def _single_candidate() -> list[CandidateInfoTuple]:
    """Return one positive and one negative candidate in one series."""
    return [
        CandidateInfoTuple(True, 8.0, "uid_a", (1.0, 1.0, 1.0)),
        CandidateInfoTuple(False, 0.0, "uid_a", (2.0, 2.0, 2.0)),
    ]


def test_luna_dataset_applies_augmentation(monkeypatch):
    """LunaDataset augments returned crops only when an augmentation config is given."""
    raw_a = np.random.default_rng(0).normal(size=CROP_SHAPE[1:]).astype(np.float32)
    monkeypatch.setattr(datasets_mod, "getCandidateInfoList", _single_candidate)
    monkeypatch.setattr(
        datasets_mod,
        "getCtRawCandidate",
        lambda _uid, _xyz, _width: (raw_a.copy(), (16, 24, 24)),
    )

    plain = LunaDataset()[0][0]
    assert torch.equal(plain, torch.from_numpy(raw_a).unsqueeze(0))

    torch.manual_seed(0)
    augmented = LunaDataset(augmentation=AugmentationConfig(flip=True, rotate=True))[0][0]
    assert augmented.shape == CROP_SHAPE
    assert not torch.allclose(augmented, plain)


def test_trainer_augments_training_split_only(tmp_path, monkeypatch):
    """Augmentation is passed to the training dataset only, and only when enabled."""
    dataset_calls: list[dict] = []

    def fake_luna_dataset(**kwargs):
        dataset_calls.append(kwargs)
        return TensorDataset(torch.randn(2, *CROP_SHAPE), torch.zeros(2, 2, dtype=torch.long))

    monkeypatch.setattr(classifier_mod, "LunaDataset", fake_luna_dataset)
    cfg = TrainingConfig(
        num_workers=0,
        val_stride=5,
        augment_flip=True,
        augment_noise=10.0,
        runs_dir=tmp_path,
    )
    trainer = classifier_mod.NoduleClassifierTrainer(cfg, device=torch.device("cpu"))
    trainer.init_train_dataloader()
    trainer.init_val_dataloader()

    assert dataset_calls[0]["augmentation"] == AugmentationConfig(flip=True, noise=10.0)
    assert "augmentation" not in dataset_calls[1]

    dataset_calls.clear()
    plain = classifier_mod.NoduleClassifierTrainer(
        TrainingConfig(num_workers=0, runs_dir=tmp_path), device=torch.device("cpu")
    )
    plain.init_train_dataloader()
    assert "augmentation" not in dataset_calls[0]


def test_training_config_augmentation_cli_preset_and_overrides(tmp_path, monkeypatch):
    """--augmented fills the preset, explicit flags override it, and bad values are rejected."""
    monkeypatch.setenv("LUNA_RUNS_DIR", str(tmp_path))

    off = TrainingConfig.from_cli([])
    assert off.augmentation_enabled is False
    assert off == TrainingConfig()

    preset = TrainingConfig.from_cli(["--augmented"])
    assert preset == TrainingConfig(
        augment_flip=True,
        augment_offset=0.1,
        augment_scale=0.2,
        augment_rotate=True,
        augment_noise=25.0,
    )

    custom = TrainingConfig.from_cli(
        ["--augmented", "--no-augment-rotate", "--augment-noise", "0"]
    )
    assert custom.augment_rotate is False
    assert custom.augment_noise == 0.0
    assert custom.augment_flip is True

    single = TrainingConfig.from_cli(["--augment-flip"])
    assert single.augment_flip is True
    assert single.augment_offset == 0.0
    assert single.augmentation_enabled is True

    for kwargs in ({"augment_offset": 1.0}, {"augment_scale": -0.1}, {"augment_noise": -5.0}):
        with pytest.raises(ValueError):
            TrainingConfig(**kwargs)
