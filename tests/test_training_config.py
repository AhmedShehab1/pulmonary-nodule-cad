"""CPU unit tests for run configuration, logging, CLI parsing, and trainer setup."""

from __future__ import annotations

import importlib
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import SimpleITK as sitk
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, TensorDataset

import pulmonary_cad
import pulmonary_cad.config as config
import pulmonary_cad.training.classifier as classifier_mod
import pulmonary_cad.utils.logging as logging_mod
from pulmonary_cad.models import NoduleClassifier3D
from pulmonary_cad.training import NoduleClassifierTrainer, TrainingConfig, main
from pulmonary_cad.utils import configure_logging
from pulmonary_cad.utils.logging import PACKAGE_LOGGER_NAME


@pytest.fixture
def isolated_package_logger():
    """Preserve and restore ``pulmonary_cad`` package logger state across a test."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    orig_handlers = list(logger.handlers)
    orig_level = logger.level
    orig_propagate = logger.propagate
    logger.handlers.clear()
    try:
        yield logger
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            if handler not in orig_handlers:
                handler.close()
        for handler in orig_handlers:
            logger.addHandler(handler)
        logger.setLevel(orig_level)
        logger.propagate = orig_propagate


def test_get_runs_dir_env_override_without_creating_dir(tmp_path, monkeypatch):
    """LUNA_RUNS_DIR overrides defaults and returns a Path without creating it."""
    target = tmp_path / "custom_runs"
    monkeypatch.setenv("LUNA_RUNS_DIR", str(target))

    resolved = config.get_runs_dir()

    assert resolved == target
    assert isinstance(resolved, Path)
    assert not target.exists()


def test_get_runs_dir_local_fallback(monkeypatch):
    """Local fallback resolves to ./runs when LUNA_RUNS_DIR is unset and Drive is absent."""
    monkeypatch.delenv("LUNA_RUNS_DIR", raising=False)
    monkeypatch.setattr(config.os.path, "exists", lambda _p: False)

    assert config.get_runs_dir() == Path("./runs")


def test_get_runs_dir_colab_drive_fallback(monkeypatch):
    """Colab fallback resolves to Drive luna16_runs when MyDrive is mounted."""
    monkeypatch.delenv("LUNA_RUNS_DIR", raising=False)
    monkeypatch.setattr(
        config.os.path,
        "exists",
        lambda p: p == "/content/drive/MyDrive",
    )

    assert config.get_runs_dir() == Path("/content/drive/MyDrive/luna16_runs")


def test_package_exports_runs_dir_helpers():
    """Top-level package re-exports get_runs_dir without eager LUNA_RUNS_DIR binding."""
    assert pulmonary_cad.get_runs_dir is config.get_runs_dir
    assert not hasattr(config, "LUNA_RUNS_DIR")
    assert not hasattr(pulmonary_cad, "LUNA_RUNS_DIR")


def test_training_config_defaults_and_runs_dir_resolution(tmp_path, monkeypatch):
    """TrainingConfig resolves runs_dir from get_runs_dir() and coerces string paths."""
    env_runs = tmp_path / "env_runs"
    monkeypatch.setenv("LUNA_RUNS_DIR", str(env_runs))

    default_cfg = TrainingConfig()
    assert default_cfg.epochs == 1
    assert default_cfg.batch_size == 32
    assert default_cfg.num_workers == 2
    assert default_cfg.lr == 0.001
    assert default_cfg.momentum == 0.9
    assert TrainingConfig.from_cli([]).momentum == 0.9
    assert default_cfg.val_stride == 10
    assert default_cfg.conv_channels == 8
    assert default_cfg.comment == "baseline"
    assert default_cfg.runs_dir == env_runs
    assert default_cfg.use_amp is True
    assert default_cfg.experiment_group == "classifier"
    assert default_cfg.enable_tensorboard is True
    assert default_cfg.save_checkpoints is True
    assert default_cfg.checkpoint_metric == "f1"
    assert default_cfg.seed is None

    boundary_cfg = TrainingConfig(momentum=0.0, val_stride=0)
    assert boundary_cfg.momentum == 0.0
    assert boundary_cfg.val_stride == 0

    explicit_str_dir = str(tmp_path / "explicit_runs")
    coerced_cfg = TrainingConfig(runs_dir=explicit_str_dir)  # type: ignore[arg-type]
    assert coerced_cfg.runs_dir == Path(explicit_str_dir)
    assert isinstance(coerced_cfg.runs_dir, Path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epochs": 0},
        {"epochs": -2},
        {"batch_size": 0},
        {"batch_size": -4},
        {"num_workers": -1},
        {"lr": 0.0},
        {"lr": -0.01},
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"momentum": -0.1},
        {"momentum": 1.0},
        {"momentum": 1.5},
        {"momentum": float("nan")},
        {"val_stride": -1},
        {"conv_channels": 0},
        {"conv_channels": -4},
        {"experiment_group": ""},
        {"experiment_group": "   "},
        {"experiment_group": "."},
        {"experiment_group": "../escape"},
        {"experiment_group": "sub/../escape"},
        {"experiment_group": "/abs/path"},
        {"checkpoint_metric": "accuracy"},
        {"checkpoint_metric": ""},
    ],
)
def test_training_config_rejects_invalid_values(kwargs):
    """Invalid training, optimizer, dataset, or model hyperparameters raise ValueError."""
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


def test_training_config_from_cli_parity(tmp_path, monkeypatch):
    """CLI parsing produces a TrainingConfig identical to direct instantiation."""
    monkeypatch.setenv("LUNA_RUNS_DIR", str(tmp_path / "runs_root"))

    cli_cfg = TrainingConfig.from_cli(
        [
            "--epochs",
            "3",
            "--batch-size",
            "16",
            "--num-workers",
            "2",
            "--lr",
            "0.005",
            "--momentum",
            "0.9",
            "--val-stride",
            "5",
            "--conv-channels",
            "16",
            "--comment",
            "exp1",
            "--experiment-group",
            "ablation",
            "--no-tensorboard",
            "--no-checkpoints",
            "--checkpoint-metric",
            "auc",
        ]
    )
    direct_cfg = TrainingConfig(
        epochs=3,
        batch_size=16,
        num_workers=2,
        lr=0.005,
        momentum=0.9,
        val_stride=5,
        conv_channels=16,
        comment="exp1",
        experiment_group="ablation",
        enable_tensorboard=False,
        save_checkpoints=False,
        checkpoint_metric="auc",
    )

    assert cli_cfg == direct_cfg


def test_training_config_from_cli_runs_dir_and_no_use_amp(tmp_path):
    """CLI parses --runs-dir as a Path and --no-use-amp as False."""
    runs_dir = tmp_path / "cli_runs"
    cfg = TrainingConfig.from_cli(["--runs-dir", str(runs_dir), "--no-use-amp"])

    assert cfg.runs_dir == runs_dir
    assert isinstance(cfg.runs_dir, Path)
    assert cfg.use_amp is False


def test_training_config_from_cli_last_flag_wins():
    """Repeated CLI options resolve to the last specified value."""
    cfg = TrainingConfig.from_cli(
        [
            "--num-workers",
            "4",
            "--num-workers",
            "2",
            "--no-use-amp",
            "--use-amp",
            "--no-tensorboard",
            "--tensorboard",
            "--checkpoints",
            "--no-checkpoints",
        ]
    )

    assert cfg.num_workers == 2
    assert cfg.use_amp is True
    assert cfg.enable_tensorboard is True
    assert cfg.save_checkpoints is False


def test_training_cli_help_exits_cleanly(capsys):
    """Passing --help exits with code 0 and renders documented flags and defaults."""
    with pytest.raises(SystemExit) as exc_info:
        TrainingConfig.from_cli(["--help"])

    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    for flag in (
        "--epochs",
        "--batch-size",
        "--num-workers",
        "--lr",
        "--momentum",
        "--val-stride",
        "--conv-channels",
        "--comment",
        "--runs-dir",
        "--use-amp",
        "--no-use-amp",
        "--experiment-group",
        "--tensorboard",
        "--no-tensorboard",
        "--checkpoints",
        "--no-checkpoints",
        "--checkpoint-metric",
        "--seed",
    ):
        assert flag in captured.out


def test_trainer_instantiation_sets_run_dir_without_mkdir(tmp_path):
    """NoduleClassifierTrainer formats run_dir under experiment_group lazily without creating it."""
    cfg = TrainingConfig(
        epochs=2,
        batch_size=8,
        num_workers=0,
        comment="smoke",
        runs_dir=tmp_path,
    )
    trainer = NoduleClassifierTrainer(cfg)

    assert trainer.config is cfg
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}\.\d{2}\.\d{2}", trainer.run_timestamp)
    assert trainer.run_name == f"{trainer.run_timestamp}_smoke"
    assert trainer.run_dir == tmp_path / "classifier" / trainer.run_name
    assert not trainer.run_dir.exists()

    custom_cfg = TrainingConfig(
        comment="ablation_run",
        runs_dir=tmp_path,
        experiment_group="baseline_v2",
    )
    custom_trainer = NoduleClassifierTrainer(custom_cfg)
    assert (
        custom_trainer.run_dir
        == tmp_path / "baseline_v2" / custom_trainer.run_name
    )
    assert not custom_trainer.run_dir.exists()


def _write_synthetic_luna_dataset(data_dir: Path) -> None:
    """Create a minimal two-scan LUNA16 fixture so a patient-level split keeps both sides."""
    subset_dir = data_dir / "subset0"
    subset_dir.mkdir(parents=True, exist_ok=True)
    series_uids = ("synth_uid_001", "synth_uid_002")

    img = sitk.Image([48, 48, 32], sitk.sitkInt16)
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetSpacing((1.0, 1.0, 1.0))
    for series_uid in series_uids:
        sitk.WriteImage(img, str(subset_dir / f"{series_uid}.mhd"))

    annotation_rows = ["seriesuid,coordX,coordY,coordZ,diameter_mm"]
    candidate_rows = ["seriesuid,coordX,coordY,coordZ,class"]
    for series_uid in series_uids:
        annotation_rows.append(f"{series_uid},24.0,24.0,16.0,6.0")
        candidate_rows.append(f"{series_uid},24.0,24.0,16.0,1")
        candidate_rows.append(f"{series_uid},18.0,18.0,16.0,0")

    (data_dir / "annotations.csv").write_text(
        "\n".join(annotation_rows) + "\n", encoding="utf-8"
    )
    (data_dir / config.get_candidates_csv_filename()).write_text(
        "\n".join(candidate_rows) + "\n", encoding="utf-8"
    )


def test_main_executes_with_explicit_argv_and_no_dir_creation(
    tmp_path, monkeypatch, isolated_package_logger
):
    """CLI main() configures logging, invokes train(), and does not create run_dir."""
    train_calls: list[NoduleClassifierTrainer] = []

    def fake_train(self):
        train_calls.append(self)
        return []

    monkeypatch.setattr(NoduleClassifierTrainer, "train", fake_train)
    runs_dir = tmp_path / "main_runs"
    trainer = main(
        [
            "--epochs",
            "2",
            "--batch-size",
            "16",
            "--num-workers",
            "0",
            "--comment",
            "cli_smoke",
            "--runs-dir",
            str(runs_dir),
            "--no-use-amp",
        ]
    )

    assert len(train_calls) == 1
    assert train_calls[0] is trainer
    assert isinstance(trainer, NoduleClassifierTrainer)
    assert trainer.config == TrainingConfig(
        epochs=2,
        batch_size=16,
        num_workers=0,
        comment="cli_smoke",
        runs_dir=runs_dir,
        use_amp=False,
    )
    assert not runs_dir.exists()
    assert not trainer.run_dir.exists()
    assert len(isolated_package_logger.handlers) == 1


def test_configure_logging_is_idempotent(isolated_package_logger):
    """Calling configure_logging repeatedly keeps one package handler and leaves root alone."""
    root_logger = logging.getLogger()
    root_handlers_before = list(root_logger.handlers)

    configure_logging()
    configure_logging()
    assert len(isolated_package_logger.handlers) == 1
    assert isolated_package_logger.level == logging.INFO
    assert isolated_package_logger.propagate is False
    assert root_logger.handlers == root_handlers_before

    configure_logging(logging.DEBUG)
    assert len(isolated_package_logger.handlers) == 1
    assert isolated_package_logger.level == logging.DEBUG


def test_importing_training_and_logging_does_not_attach_handlers(isolated_package_logger):
    """Importing utils.logging and training modules attaches no handlers at import time."""
    importlib.reload(logging_mod)
    importlib.reload(classifier_mod)

    assert isolated_package_logger.handlers == []


def test_module_cli_invocation_logs_under_package_logger(tmp_path):
    """Running python -m pulmonary_cad.training.classifier runs training without runpy warnings."""
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    runs_dir = tmp_path / "subprocess_runs"
    _write_synthetic_luna_dataset(data_dir)

    env = {
        **os.environ,
        "LUNA_DATA_DIR": str(data_dir),
        "LUNA_CACHE_DIR": str(cache_dir),
    }
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning:runpy",
            "-m",
            "pulmonary_cad.training.classifier",
            "--epochs",
            "1",
            "--batch-size",
            "2",
            "--num-workers",
            "0",
            "--val-stride",
            "2",
            "--conv-channels",
            "4",
            "--comment",
            "mod_smoke",
            "--runs-dir",
            str(runs_dir),
            "--no-use-amp",
            "--no-tensorboard",
            "--no-checkpoints",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )

    combined = result.stdout + result.stderr
    assert "pulmonary_cad.training.classifier" in combined
    assert "Initialized NoduleClassifierTrainer" in combined
    assert "E1 trn" in combined
    assert "E1 val" in combined
    summaries = list(runs_dir.glob("classifier/*_mod_smoke/run_summary.json"))
    assert len(summaries) == 1
    run_dir = summaries[0].parent
    assert not (run_dir / "tb").exists()
    assert not (run_dir / "checkpoints").exists()


def test_cli_wrapper_returns_zero_exit_code(
    tmp_path, monkeypatch, isolated_package_logger
):
    """Console entry point wrapper returns 0 without creating run directories."""
    monkeypatch.setattr(classifier_mod.NoduleClassifierTrainer, "train", lambda _self: [])
    runs_dir = tmp_path / "cli_wrapper_runs"
    exit_code = classifier_mod.cli(
        ["--comment", "wrapper_smoke", "--runs-dir", str(runs_dir)]
    )

    assert exit_code == 0
    assert not runs_dir.exists()


def test_trainer_wires_model_and_optimizer(tmp_path):
    """Trainer binds NoduleClassifier3D and SGD with matching parameters and hyperparameters."""
    cfg = TrainingConfig(
        batch_size=8,
        num_workers=0,
        lr=0.0025,
        momentum=0.95,
        conv_channels=4,
        runs_dir=tmp_path,
    )
    trainer = classifier_mod.NoduleClassifierTrainer(cfg, device=torch.device("cpu"))

    assert trainer.device == torch.device("cpu")
    assert isinstance(trainer.model, NoduleClassifier3D)
    assert trainer.model.backbone[0].conv1.out_channels == 4
    assert all(p.device.type == "cpu" for p in trainer.model.parameters())

    assert isinstance(trainer.optimizer, torch.optim.SGD)
    assert len(trainer.optimizer.param_groups) == 1
    group = trainer.optimizer.param_groups[0]
    assert group["lr"] == pytest.approx(0.0025)
    assert group["momentum"] == pytest.approx(0.95)
    assert [id(p) for p in group["params"]] == [
        id(p) for p in trainer.model.parameters()
    ]


def test_trainer_dataloader_factories_are_lazy_and_configured(tmp_path, monkeypatch):
    """Train and validation DataLoaders are lazily built with expected samplers and flags."""
    dataset_calls: list[dict] = []

    def fake_luna_dataset(*, val_stride: int = 0, isValSet_bool: bool | None = None):
        dataset_calls.append({"val_stride": val_stride, "isValSet_bool": isValSet_bool})
        return TensorDataset(torch.randn(6, 1, 32, 48, 48), torch.zeros(6, 2, dtype=torch.long))

    monkeypatch.setattr(classifier_mod, "LunaDataset", fake_luna_dataset)

    cfg = TrainingConfig(
        batch_size=2,
        num_workers=0,
        val_stride=5,
        runs_dir=tmp_path,
    )
    trainer = classifier_mod.NoduleClassifierTrainer(cfg, device=torch.device("cpu"))
    assert dataset_calls == []

    train_dl = trainer.init_train_dataloader()
    val_dl = trainer.init_val_dataloader()

    assert dataset_calls == [
        {"val_stride": 5, "isValSet_bool": False},
        {"val_stride": 5, "isValSet_bool": True},
    ]
    assert isinstance(train_dl, DataLoader)
    assert isinstance(val_dl, DataLoader)
    assert isinstance(train_dl.sampler, RandomSampler)
    assert isinstance(val_dl.sampler, SequentialSampler)
    assert train_dl.batch_size == 2
    assert val_dl.batch_size == 2
    assert train_dl.pin_memory is False
    assert val_dl.pin_memory is False
    assert train_dl.persistent_workers is False
    assert val_dl.persistent_workers is False

    # Verify persistent_workers and pin_memory wiring without spawning worker processes.
    trainer.config.num_workers = 2
    trainer.device = torch.device("cuda")
    cuda_train_dl = trainer.init_train_dataloader()
    cuda_val_dl = trainer.init_val_dataloader()

    assert cuda_train_dl.num_workers == 2
    assert cuda_val_dl.num_workers == 2
    assert cuda_train_dl.pin_memory is True
    assert cuda_val_dl.pin_memory is True
    assert cuda_train_dl.persistent_workers is True
    assert cuda_val_dl.persistent_workers is True
