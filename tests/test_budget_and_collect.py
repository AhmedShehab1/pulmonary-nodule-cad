"""Unit tests for scripts/estimate_cache_budget.py and scripts/collect_run_summaries.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


budget_mod = _load_script("estimate_cache_budget", "scripts/estimate_cache_budget.py")
collect_mod = _load_script("collect_run_summaries", "scripts/collect_run_summaries.py")


def test_projection_arithmetic_matches_reference_run():
    """Default subset0 V1 reference yields exact float32 and int16 upper-bound byte rates."""
    rates = budget_mod.project_bytes_per_candidate(
        reference_candidates=56_938,
        reference_mib=16_312.0,
        crop_shape=(32, 48, 48),
    )
    assert rates.f32_measured_bytes == pytest.approx(300_403.45, abs=0.05)
    assert rates.overhead_bytes == pytest.approx(5_491.45, abs=0.05)
    assert rates.i16_upper_bytes == pytest.approx(152_947.45, abs=0.05)


def test_verdict_exit_codes_all_rolling_and_stop():
    """Verdict returns 0 (all fits), 3 (rolling only), and 2 (STOP message) accurately."""
    gib = 1 << 30
    code_all, status_all, _ = budget_mod.evaluate_verdict(150 * gib, 120 * gib, 80 * gib)
    assert (code_all, status_all) == (0, "FITS_ALL")

    code_roll, status_roll, _ = budget_mod.evaluate_verdict(100 * gib, 120 * gib, 80 * gib)
    assert (code_roll, status_roll) == (3, "FITS_ROLLING_ONLY")

    code_stop, status_stop, msg_stop = budget_mod.evaluate_verdict(
        50 * gib, 120 * gib, 80 * gib
    )
    assert (code_stop, status_stop) == (2, "DOES_NOT_FIT")
    assert msg_stop.startswith("STOP:")


def _write_fake_subset_zip(zip_path: Path, subset_name: str, uids: list[str], raw_size: int) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for uid in uids:
            zf.writestr(f"{subset_name}/{uid}.mhd", "ObjectType = Image\n")
            zf.writestr(f"{subset_name}/{uid}.raw", b"\x00" * raw_size)


def test_budget_counts_from_zip_central_directory_and_checks_protagonist(
    tmp_path, monkeypatch
):
    """Counting reads zip central directories without extracting and verifies subset9 protagonist."""
    data_dir = tmp_path / "data"
    archive_dir = tmp_path / "archives"
    cache_dir = tmp_path / "cache"
    data_dir.mkdir()
    archive_dir.mkdir()
    cache_dir.mkdir()

    _write_fake_subset_zip(archive_dir / "subset0.zip", "subset0", ["u0_a", "u0_b"], raw_size=1024)
    _write_fake_subset_zip(archive_dir / "subset1.zip", "subset1", ["u1_a"], raw_size=2048)
    _write_fake_subset_zip(archive_dir / "subset9.zip", "subset9", ["u9_protag"], raw_size=512)

    (data_dir / "candidates_V2.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,class\n"
        "u0_a,0,0,0,1\n"
        "u0_a,1,0,0,0\n"
        "u0_b,2,0,0,0\n"
        "u1_a,3,0,0,1\n"
        "u1_a,4,0,0,0\n"
        "u9_protag,5,0,0,1\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"protagonist": {"series_uid": "u9_protag"}}),
        encoding="utf-8",
    )
    json_out = tmp_path / "budget.json"
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)

    exit_code = budget_mod.main(
        [
            "--data-dir", str(data_dir),
            "--archive-dir", str(archive_dir),
            "--cache-dir", str(cache_dir),
            "--subsets", "0", "1",
            "--manifest", str(manifest),
            "--json-out", str(json_out),
        ]
    )
    assert exit_code == 0
    assert not (data_dir / "subset0").exists()  # proved no extraction occurred

    report = json.loads(json_out.read_text(encoding="utf-8"))
    by_name = {s["name"]: s for s in report["subsets"]}
    assert by_name["subset0"]["scans"] == 2
    assert by_name["subset0"]["candidates_total"] == 3
    assert by_name["subset0"]["candidates_positive"] == 1
    assert by_name["subset1"]["scans"] == 1
    assert by_name["subset1"]["candidates_total"] == 2
    assert by_name["subset1"]["candidates_positive"] == 1
    assert report["protagonist_check"] == {
        "checked": True,
        "in_requested_subsets": False,
        "in_subset9": True,
    }
    assert "u9_protag" not in json_out.read_text(encoding="utf-8")


def test_collect_run_summaries_copies_only_allowed_json_and_builds_index(tmp_path):
    """Collector copies run_summary/eval JSONs only, skipping checkpoints and TensorBoard logs."""
    runs_root = tmp_path / "runs" / "act2_subsets0-5"
    dest = tmp_path / "deck_runs"

    run_a = runs_root / "2026-12-12_10.00.00_aug_s1"
    (run_a / "checkpoints").mkdir(parents=True)
    (run_a / "tb" / "val").mkdir(parents=True)
    (run_a / "checkpoints" / "best.pt").write_bytes(b"fake-weights")
    (run_a / "tb" / "val" / "events.out.tfevents.1").write_bytes(b"fake-tb")
    (run_a / "run_summary.json").write_text(
        json.dumps(
            {
                "run_name": "2026-12-12_10.00.00_aug_s1",
                "status": "completed",
                "seed": 1,
                "config": {"comment": "aug_s1"},
            }
        ),
        encoding="utf-8",
    )
    (run_a / "eval_val.json").write_text('{"split": "val"}', encoding="utf-8")
    (run_a / "extra_debug.json").write_text('{"ignore": true}', encoding="utf-8")

    # Directory without run_summary.json should be skipped cleanly.
    (runs_root / "_deck_export").mkdir(parents=True)

    exit_code = collect_mod.main(["--runs-root", str(runs_root), "--dest", str(dest)])
    assert exit_code == 0

    copied_dir = dest / "2026-12-12_10.00.00_aug_s1"
    assert (copied_dir / "run_summary.json").is_file()
    assert (copied_dir / "eval_val.json").is_file()
    assert not (copied_dir / "eval_test.json").exists()
    assert not (copied_dir / "checkpoints").exists()
    assert not (copied_dir / "tb").exists()
    assert not (copied_dir / "extra_debug.json").exists()
    assert not (dest / "_deck_export").exists()

    index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
    assert index["kind"] == "act2_run_index"
    assert index["runs"] == [
        {
            "run_name": "2026-12-12_10.00.00_aug_s1",
            "status": "completed",
            "comment": "aug_s1",
            "seed": 1,
            "files": ["run_summary.json", "eval_val.json"],
        }
    ]
