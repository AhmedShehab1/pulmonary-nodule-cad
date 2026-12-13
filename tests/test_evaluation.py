"""Unit and CLI guard tests for classifier evaluation, FROC, and final-test rules."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import torch

from pulmonary_cad.data import (
    CandidateInfoTuple,
    getCandidateInfoList,
    getCt,
    get_raw_cache_scope,
)
from pulmonary_cad.data.datasets import _get_raw_cache, _get_raw_candidate_fn
from pulmonary_cad.models import NoduleClassifier3D
from pulmonary_cad.training.evaluation import (
    EvaluationInputs,
    ProtagonistSpec,
    ReportMetadata,
    build_report,
    choose_threshold,
    confusion_at,
    froc,
    match_nodules,
    operating_point,
    select_failure_case,
    threshold_for_fp_budget,
)
from pulmonary_cad.utils.logging import PACKAGE_LOGGER_NAME
from pulmonary_cad.utils.provenance import sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_SCRIPT_PATH = REPO_ROOT / "scripts" / "evaluate_classifier.py"


def _load_eval_script():
    spec = importlib.util.spec_from_file_location("evaluate_classifier", EVAL_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


eval_cli = _load_eval_script()


@pytest.fixture(autouse=True)
def _restore_package_logger():
    """Keep eval_cli.main()'s configure_logging() from leaking logger state across tests."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    orig_handlers = list(logger.handlers)
    orig_level = logger.level
    orig_propagate = logger.propagate
    try:
        yield
    finally:
        for handler in list(logger.handlers):
            if handler not in orig_handlers:
                logger.removeHandler(handler)
                handler.close()
        logger.setLevel(orig_level)
        logger.propagate = orig_propagate


def _synthetic_eval_inputs() -> EvaluationInputs:
    """Three-scan fixture with multi-candidate nodule, ceiling gap, and protagonist."""
    candidates = [
        # scan_a: 2 positives matching the 10 mm nodule + 2 negatives
        CandidateInfoTuple(True, 10.0, "uid_scan_a", (10.0, 10.0, 10.0)),
        CandidateInfoTuple(True, 10.0, "uid_scan_a", (11.0, 10.0, 10.0)),
        CandidateInfoTuple(False, 0.0, "uid_scan_a", (20.0, 20.0, 20.0)),
        CandidateInfoTuple(False, 0.0, "uid_scan_a", (30.0, 30.0, 30.0)),
        # scan_b: 1 positive for 12 mm nodule, 0 candidates for 5 mm nodule (ceiling miss), 2 negatives
        CandidateInfoTuple(True, 12.0, "uid_scan_b", (50.0, 50.0, 50.0)),
        CandidateInfoTuple(False, 0.0, "uid_scan_b", (60.0, 60.0, 60.0)),
        CandidateInfoTuple(False, 0.0, "uid_scan_b", (70.0, 70.0, 70.0)),
        # scan_c (protagonist): 1 positive for 6.4 mm nodule, 2 negatives
        CandidateInfoTuple(True, 6.4, "uid_scan_c", (100.0, 40.0, -140.0)),
        CandidateInfoTuple(False, 0.0, "uid_scan_c", (120.0, 40.0, -140.0)),
        CandidateInfoTuple(False, 0.0, "uid_scan_c", (130.0, 40.0, -140.0)),
    ]
    scores = np.array(
        [0.20, 0.85, 0.70, 0.40, 0.30, 0.60, 0.40, 0.90, 0.50, 0.10],
        dtype=np.float32,
    )
    annotations = {
        "uid_scan_a": [((10.0, 10.0, 10.0), 10.0)],
        "uid_scan_b": [
            ((50.0, 50.0, 50.0), 12.0),
            ((90.0, 90.0, 90.0), 5.0),  # absent from candidate list
        ],
        "uid_scan_c": [((100.2, 40.1, -140.0), 6.4)],
    }
    return EvaluationInputs(
        candidates=candidates,
        scores=scores,
        annotations=annotations,
        scan_uids=("uid_scan_a", "uid_scan_b", "uid_scan_c"),
        protagonist=ProtagonistSpec(
            series_uid="uid_scan_c",
            annotation_xyz_mm=(100.2, 40.1, -140.0),
        ),
    )


def test_confusion_counts_use_strict_threshold_inequality():
    """Predictions are positive strictly when score > threshold."""
    labels = np.array([1, 1, 0, 0], dtype=np.int64)
    scores = np.array([0.8, 0.5, 0.5, 0.2], dtype=np.float32)
    assert confusion_at(labels, scores, 0.5) == {"tp": 1, "fp": 0, "tn": 2, "fn": 1}


def test_threshold_for_fp_budget_respects_budget_even_with_ties():
    """Threshold guarantees FP <= floor(fp_per_scan * n_scans) including tie clusters."""
    neg_scores = np.array([0.9, 0.7, 0.7, 0.7, 0.4, 0.1], dtype=np.float32)
    # 2 scans * 1.0 FP/scan = budget 2; 3rd largest is 0.7 -> strictly > 0.7 gives 1 FP <= 2.
    threshold = threshold_for_fp_budget(neg_scores, n_scans=2, fp_per_scan=1.0)
    assert threshold == pytest.approx(0.7)
    assert int(np.sum(neg_scores > threshold)) <= 2

    # Budget covering all negatives returns 0.0.
    assert threshold_for_fp_budget(neg_scores, n_scans=2, fp_per_scan=8.0) == 0.0


def test_nodule_matching_ceiling_and_multi_candidate_recall():
    """Multi-candidate nodules count once if any positive exceeds threshold; ceiling tracks coverage."""
    inputs = _synthetic_eval_inputs()
    matches = match_nodules(inputs.candidates, inputs.annotations, inputs.scan_uids)
    assert len(matches) == 4  # 1 + 2 + 1 annotated nodules

    # At threshold 0.5: scan_a found via second candidate (0.85 > 0.5), scan_b missed (0.30),
    # scan_b's 5 mm nodule is outside V2 ceiling, scan_c found (0.90).
    op = operating_point(inputs, matches, threshold=0.5)
    assert op["nodules"]["total"] == 4
    assert op["nodules"]["v2_ceiling"] == 3
    assert op["nodules"]["found"] == 2
    assert op["nodules"]["recall"] == pytest.approx(2 / 4)
    assert op["nodules"]["recall_within_ceiling"] == pytest.approx(2 / 3)


def test_froc_val_threshold_and_deidentified_protagonist_and_failure_case():
    """Val threshold applies unchanged to test; protagonist and failure case omit UIDs."""
    inputs = _synthetic_eval_inputs()
    matches = match_nodules(inputs.candidates, inputs.annotations, inputs.scan_uids)
    froc_points = froc(inputs, matches)
    assert [p["target_fp_per_scan"] for p in froc_points] == [0.5, 1.0, 2.0, 4.0, 8.0]
    for point in froc_points:
        assert point["fp_per_scan"] <= point["target_fp_per_scan"] + 1e-12

    val_threshold = choose_threshold(froc_points, target_fp=1.0)
    meta = ReportMetadata(
        split="test",
        final_test=True,
        git_info={"commit": "abc123", "dirty": False},
        checkpoint={"path": "best.pt", "sha256": "deadbeef", "epoch": 5, "run_name": "r1"},
        data_info={"candidates_csv": "candidates_V2.csv", "subsets": ["subset9"]},
    )
    report = build_report(
        inputs,
        meta,
        external_threshold=val_threshold,
        threshold_source="validation:eval_val.json",
    )

    assert report["chosen_threshold"]["value"] == pytest.approx(val_threshold)
    assert report["protagonist"]["scan"] == "act1_protagonist"
    assert report["protagonist"]["act1_nodule"]["diameter_mm"] == pytest.approx(6.4)
    assert report["protagonist"]["act1_nodule"]["found"] is True
    assert report["failure_case"]["kind"] == "false_negative"
    assert report["failure_case"]["diameter_mm"] == pytest.approx(12.0)
    assert report["failure_case"]["scan_ordinal"] == 1

    serialized = json.dumps(report)
    for uid in inputs.scan_uids:
        assert uid not in serialized


def test_failure_case_tie_breakers_and_fp_fallback():
    """Tie-break missed nodules by scan_ordinal then xyz; fall back to highest FP if none missed."""
    candidates = [
        CandidateInfoTuple(True, 8.0, "uid_1", (5.0, 1.0, 1.0)),
        CandidateInfoTuple(True, 8.0, "uid_0", (2.0, 1.0, 1.0)),
        CandidateInfoTuple(True, 8.0, "uid_0", (1.0, 1.0, 1.0)),
        CandidateInfoTuple(False, 0.0, "uid_1", (9.0, 9.0, 9.0)),
        CandidateInfoTuple(False, 0.0, "uid_0", (8.0, 8.0, 8.0)),
    ]
    annotations = {
        "uid_0": [((2.0, 1.0, 1.0), 8.0), ((1.0, 1.0, 1.0), 8.0)],
        "uid_1": [((5.0, 1.0, 1.0), 8.0)],
    }
    # All three equal-diameter nodules missed -> scan_ordinal 0, lowest x=1.0 wins.
    missed_inputs = EvaluationInputs(
        candidates=candidates,
        scores=np.array([0.1, 0.1, 0.1, 0.8, 0.8], dtype=np.float32),
        annotations=annotations,
        scan_uids=("uid_0", "uid_1"),
    )
    matches = match_nodules(candidates, annotations, ("uid_0", "uid_1"))
    fn_case = select_failure_case(missed_inputs, matches, threshold=0.5)
    assert fn_case is not None
    assert fn_case["kind"] == "false_negative"
    assert fn_case["scan_ordinal"] == 0
    assert fn_case["center_xyz_mm"] == [1.0, 1.0, 1.0]

    # All nodules found -> highest-scoring FP fallback (tie at 0.8 -> scan_ordinal 0 wins).
    found_inputs = EvaluationInputs(
        candidates=candidates,
        scores=np.array([0.95, 0.95, 0.95, 0.8, 0.8], dtype=np.float32),
        annotations=annotations,
        scan_uids=("uid_0", "uid_1"),
    )
    fp_case = select_failure_case(found_inputs, matches, threshold=0.5)
    assert fp_case is not None
    assert fp_case["kind"] == "false_positive"
    assert fp_case["scan_ordinal"] == 0
    assert fp_case["score"] == pytest.approx(0.8)


def test_evaluate_cli_enforces_final_test_flags_sha_and_no_overwrite(tmp_path):
    """CLI rejects missing --final-test, missing/mismatched --threshold-from, and overwrites."""
    ckpt = tmp_path / "run" / "checkpoints" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    torch.save({"config": {"conv_channels": 4, "val_stride": 2}, "model_state_dict": {}}, ckpt)

    with pytest.raises(SystemExit):
        eval_cli.main(["--checkpoint", str(ckpt), "--split", "test"])

    with pytest.raises(SystemExit):
        eval_cli.main(["--checkpoint", str(ckpt), "--split", "test", "--final-test"])

    with pytest.raises(SystemExit):
        eval_cli.main(["--checkpoint", str(ckpt), "--split", "val", "--final-test"])

    val_json = tmp_path / "eval_val.json"
    val_json.write_text(
        json.dumps(
            {
                "split": "val",
                "checkpoint": {"sha256": "wrong_sha"},
                "chosen_threshold": {"value": 0.5},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit):
        eval_cli.main(
            ["--checkpoint", str(ckpt), "--split", "val", "--threshold-from", str(val_json)]
        )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        eval_cli.main(
            [
                "--checkpoint",
                str(ckpt),
                "--split",
                "test",
                "--final-test",
                "--threshold-from",
                str(val_json),
            ]
        )

    # Matching SHA still refuses to overwrite an existing final-test report.
    val_json.write_text(
        json.dumps(
            {
                "split": "val",
                "checkpoint": {"sha256": sha256_file(ckpt)},
                "chosen_threshold": {"value": 0.5},
            }
        ),
        encoding="utf-8",
    )
    existing_out = tmp_path / "eval_test.json"
    existing_out.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="overwrite"):
        eval_cli.main(
            [
                "--checkpoint",
                str(ckpt),
                "--split",
                "test",
                "--final-test",
                "--threshold-from",
                str(val_json),
                "--out",
                str(existing_out),
            ]
        )


def _write_eval_scan(subset_dir: Path, series_uid: str) -> None:
    subset_dir.mkdir(parents=True, exist_ok=True)
    img = sitk.Image([48, 48, 32], sitk.sitkInt16)
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(img, str(subset_dir / f"{series_uid}.mhd"))


def _prepare_e2e_eval_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create synthetic subset0 data, manifest, and a saved best.pt checkpoint."""
    data_dir = tmp_path / "data"
    for uid in ("s0_a", "s0_b"):
        _write_eval_scan(data_dir / "subset0", uid)

    all_uids = ["s0_a", "s0_b", "s9_protag"]
    (data_dir / "annotations.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,diameter_mm\n"
        + "\n".join(f"{u},24.0,24.0,16.0,6.4" for u in all_uids)
        + "\n",
        encoding="utf-8",
    )
    (data_dir / "candidates_V2.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,class\n"
        + "\n".join(f"{u},24.0,24.0,16.0,1\n{u},16.0,16.0,16.0,0" for u in all_uids)
        + "\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "protagonist": {
                    "series_uid": "s9_protag",
                    "annotation_xyz_mm": [24.0, 24.0, 16.0],
                }
            }
        ),
        encoding="utf-8",
    )

    run_dir = tmp_path / "runs" / "act2_subsets0-5" / "2026-12-12_00.00.00_test"
    ckpt_path = run_dir / "checkpoints" / "best.pt"
    ckpt_path.parent.mkdir(parents=True)
    model = NoduleClassifier3D(conv_channels=4)
    torch.save(
        {
            "epoch": 3,
            "total_training_samples": 100,
            "model_state_dict": model.state_dict(),
            "config": {"conv_channels": 4, "val_stride": 2},
        },
        ckpt_path,
    )
    return data_dir, run_dir, ckpt_path, manifest


def _reset_eval_caches() -> None:
    getCandidateInfoList.cache_clear()
    getCt.cache_clear()
    _get_raw_cache.cache_clear()
    _get_raw_candidate_fn.cache_clear()


def test_evaluate_cli_end_to_end_val_then_final_test(tmp_path, monkeypatch, caplog):
    """End-to-end CLI pass writes de-identified eval_val.json then eval_test.json."""
    data_dir, run_dir, ckpt_path, manifest = _prepare_e2e_eval_fixture(tmp_path)
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("LUNA_DATA_DIR", str(data_dir))
    monkeypatch.setenv("LUNA_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("LUNA_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)

    scope = get_raw_cache_scope()
    _reset_eval_caches()
    try:
        eval_cli.main(
            [
                "--checkpoint", str(ckpt_path),
                "--split", "val",
                "--manifest", str(manifest),
                "--num-workers", "0",
                "--device", "cpu",
            ]
        )
        val_out = run_dir / "eval_val.json"
        val_report = json.loads(val_out.read_text(encoding="utf-8"))
        assert val_report["split"] == "val"
        assert val_report["failure_case"] is None

        # Stage subset9 ONLY for the single final-test run.
        _write_eval_scan(data_dir / "subset9", "s9_protag")
        getCandidateInfoList.cache_clear()

        with caplog.at_level("WARNING"):
            eval_cli.main(
                [
                    "--checkpoint", str(ckpt_path),
                    "--split", "test",
                    "--final-test",
                    "--threshold-from", str(val_out),
                    "--manifest", str(manifest),
                    "--num-workers", "0",
                    "--device", "cpu",
                ]
            )
        assert "FINAL TEST" in caplog.text
        test_out = run_dir / "eval_test.json"
        test_report = json.loads(test_out.read_text(encoding="utf-8"))
        assert test_report["split"] == "test"
        assert test_report["final_test"] is True
        assert test_report["protagonist"]["scan"] == "act1_protagonist"
        assert "s9_protag" not in test_out.read_text(encoding="utf-8")
    finally:
        _get_raw_cache(str(cache_dir), scope).close()
        _reset_eval_caches()
