"""CPU unit tests for run configuration, logging, CLI parsing, and trainer setup."""

from __future__ import annotations

import importlib
import logging
import re
import subprocess
import sys
from pathlib import Path

import pytest

import pulmonary_cad
import pulmonary_cad.config as config
import pulmonary_cad.training.classifier as classifier_mod
import pulmonary_cad.utils.logging as logging_mod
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
    assert default_cfg.comment == "baseline"
    assert default_cfg.runs_dir == env_runs
    assert default_cfg.use_amp is True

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
    ],
)
def test_training_config_rejects_invalid_values(kwargs):
    """Non-positive epochs/batch_size and negative num_workers raise ValueError."""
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
            "--comment",
            "exp1",
        ]
    )
    direct_cfg = TrainingConfig(epochs=3, batch_size=16, num_workers=2, comment="exp1")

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
        ]
    )

    assert cfg.num_workers == 2
    assert cfg.use_amp is True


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
        "--comment",
        "--runs-dir",
        "--use-amp",
        "--no-use-amp",
    ):
        assert flag in captured.out


def test_trainer_instantiation_sets_run_dir_without_mkdir(tmp_path):
    """NoduleClassifierTrainer formats run_dir under runs_dir lazily without creating it."""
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
    assert trainer.run_dir == tmp_path / trainer.run_name
    assert not trainer.run_dir.exists()


def test_main_executes_with_explicit_argv_and_no_dir_creation(
    tmp_path, isolated_package_logger
):
    """CLI main() configures logging, builds trainer, and does not create run_dir."""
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
    """Running python -m pulmonary_cad.training.classifier emits logs without runpy warnings."""
    runs_dir = tmp_path / "subprocess_runs"
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::RuntimeWarning:runpy",
            "-m",
            "pulmonary_cad.training.classifier",
            "--comment",
            "mod_smoke",
            "--runs-dir",
            str(runs_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    combined = result.stdout + result.stderr
    assert "pulmonary_cad.training.classifier" in combined
    assert "Initialized NoduleClassifierTrainer" in combined
    assert "Dry-run ready" in combined
    assert not runs_dir.exists()


def test_cli_wrapper_returns_zero_exit_code(tmp_path, isolated_package_logger):
    """Console entry point wrapper returns 0 without creating run directories."""
    runs_dir = tmp_path / "cli_wrapper_runs"
    exit_code = classifier_mod.cli(
        ["--comment", "wrapper_smoke", "--runs-dir", str(runs_dir)]
    )

    assert exit_code == 0
    assert not runs_dir.exists()
