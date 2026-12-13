"""Unit tests for scripts/export_tb_curves.py."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
from torch.utils.tensorboard import SummaryWriter

from pulmonary_cad.training.metrics import EpochMetrics

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_tb_curves.py"


def _load_curves_module():
    spec = importlib.util.spec_from_file_location("export_tb_curves", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


curves_mod = _load_curves_module()


def _write_metrics_to_tb(writer: SummaryWriter, metrics: EpochMetrics, step: int) -> None:
    """Write finite scalars matching NoduleClassifierTrainer._write_finite_scalars."""
    for tag, value in metrics.to_scalar_dict().items():
        if math.isfinite(value):
            writer.add_scalar(tag, value, global_step=step)


def _create_synthetic_run(
    runs_root: Path,
    run_name: str,
    *,
    epoch_specs: list[tuple[int, EpochMetrics, EpochMetrics]],
    summary_payload: dict | None = None,
) -> Path:
    """Create a synthetic run directory with real TensorBoard event files."""
    run_dir = runs_root / run_name
    trn_writer = SummaryWriter(log_dir=str(run_dir / "tb" / "trn"))
    val_writer = SummaryWriter(log_dir=str(run_dir / "tb" / "val"))
    try:
        for step, trn_m, val_m in epoch_specs:
            _write_metrics_to_tb(trn_writer, trn_m, step)
            _write_metrics_to_tb(val_writer, val_m, step)
        trn_writer.flush()
        val_writer.flush()
    finally:
        trn_writer.close()
        val_writer.close()

    if summary_payload is not None:
        (run_dir / "run_summary.json").write_text(
            json.dumps(summary_payload), encoding="utf-8"
        )
    return run_dir


def _seed_sample_runs(runs_root: Path) -> None:
    """Populate a balanced run, an unbalanced run (NaN precision), and a non-run dir."""
    runs_root.mkdir(parents=True, exist_ok=True)
    (runs_root / "_deck_export").mkdir()

    balanced_specs = [
        (
            50_000,
            EpochMetrics(0.54, 0.50, 0.58, 72.5, 75.2, 69.8, 18800, 25000, 17450, 25000, 0.74, 0.70, 0.72, 0.80),
            EpochMetrics(0.31, 0.30, 0.60, 89.5, 89.5, 76.1, 41300, 46128, 83, 109, 0.017, 0.761, 0.033, 0.90),
        ),
        (
            100_000,
            EpochMetrics(0.35, 0.32, 0.38, 85.0, 88.9, 81.1, 22225, 25000, 20275, 25000, 0.88, 0.81, 0.84, 0.92),
            EpochMetrics(0.13, 0.12, 0.55, 96.9, 97.0, 78.9, 44736, 46128, 86, 109, 0.058, 0.789, 0.108, 0.95),
        ),
    ]
    _create_synthetic_run(
        runs_root,
        "2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1",
        epoch_specs=balanced_specs,
        summary_payload={
            "run_name": "2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1",
            "status": "completed",
            "seed": 1,
            "config": {"comment": "balanced_aug_nonoise_e30_s1"},
            "best": {"epoch": 2},
        },
    )

    unbalanced_specs = [
        (
            406_592,
            EpochMetrics(0.016, 0.002, 6.9, 99.76, 100.0, 0.0, 405757, 405757, 0, 835, math.nan, 0.0, 0.0, 0.51),
            EpochMetrics(0.020, 0.002, 7.5, 99.76, 100.0, 0.0, 46128, 46128, 0, 109, math.nan, 0.0, 0.0, 0.51),
        ),
    ]
    _create_synthetic_run(
        runs_root,
        "2026-12-12_21.00.32_unbalanced_baseline_s1",
        epoch_specs=unbalanced_specs,
        summary_payload=None,
    )


def test_export_tb_curves_reads_train_val_metrics_and_handles_missing_precision(tmp_path):
    """Exporter extracts all 5 scalar curves, maps omitted NaN tags to null, and skips non-runs."""
    runs_root = tmp_path / "act2_subsets0-5"
    _seed_sample_runs(runs_root)

    assert curves_mod.main(["--runs-root", str(runs_root)]) == 0

    default_dest = runs_root / "_deck_export" / "curves"
    index = json.loads((default_dest / "index.json").read_text(encoding="utf-8"))
    assert index["kind"] == "act2_tb_curves_index"
    assert [entry["run_name"] for entry in index["runs"]] == [
        "2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1",
        "2026-12-12_21.00.32_unbalanced_baseline_s1",
    ]
    assert (index["runs"][0]["best_epoch"], index["runs"][0]["epochs"]) == (2, 2)
    assert index["runs"][1]["best_epoch"] is None

    bal = json.loads(
        (default_dest / "2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1.json").read_text(
            encoding="utf-8"
        )
    )
    assert bal["kind"] == "act2_tb_curves"
    assert bal["comment"] == "balanced_aug_nonoise_e30_s1"
    assert (bal["epochs"][0]["epoch"], bal["epochs"][0]["step"]) == (1, 50_000)
    assert bal["epochs"][0]["train"]["loss"] == pytest.approx(0.54, abs=1e-5)
    assert bal["epochs"][0]["train"]["correct_pos"] == pytest.approx(69.8, abs=1e-4)
    assert bal["epochs"][0]["train"]["correct_neg"] == pytest.approx(75.2, abs=1e-4)
    assert bal["epochs"][0]["train"]["recall"] == pytest.approx(0.70, abs=1e-5)
    assert bal["epochs"][0]["train"]["precision"] == pytest.approx(0.74, abs=1e-5)
    assert bal["epochs"][1]["val"]["loss"] == pytest.approx(0.13, abs=1e-5)
    assert bal["epochs"][1]["val"]["correct_pos"] == pytest.approx(78.9, abs=1e-4)
    assert bal["epochs"][1]["val"]["precision"] == pytest.approx(0.058, abs=1e-5)

    unbal = json.loads(
        (default_dest / "2026-12-12_21.00.32_unbalanced_baseline_s1.json").read_text(
            encoding="utf-8"
        )
    )
    assert unbal["epochs"][0]["train"]["precision"] is None
    assert unbal["epochs"][0]["val"]["precision"] is None
    assert unbal["epochs"][0]["val"]["correct_pos"] == pytest.approx(0.0)
    assert unbal["epochs"][0]["val"]["correct_neg"] == pytest.approx(100.0)


def test_export_tb_curves_raises_when_runs_root_missing(tmp_path):
    """Missing runs root fails fast with FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        curves_mod.export_tb_curves(tmp_path / "does_not_exist", tmp_path / "out")
