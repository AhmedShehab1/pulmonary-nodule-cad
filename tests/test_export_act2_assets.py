"""CPU unit tests for scripts/export_act2_assets.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_act2_assets.py"

PROTAG_UID = "1.3.6.1.4.1.14519.5.2.1.6279.6001.1000"
FAILURE_UID = "1.3.6.1.4.1.14519.5.2.1.6279.6001.3000"
DECOY_UID = "1.3.6.1.4.1.14519.5.2.1.6279.6001.2000"


def _load_module():
    spec = importlib.util.spec_from_file_location("export_act2_assets", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


act2_mod = _load_module()


def _write_synthetic_scan(target_dir: Path, series_uid: str, nodule_hu: int) -> tuple[Path, Path]:
    """Create a synthetic (40, 64, 64) MetaIO CT scan with out-of-range HU markers."""
    target_dir.mkdir(parents=True, exist_ok=True)
    volume = np.full((40, 64, 64), -1000, dtype=np.int16)
    volume[:, 0:4, 0:4] = -2048
    volume[:, 10:54, 10:54] = -500
    volume[:, 46:50, 46:50] = 2400
    for depth in range(40):
        volume[depth, 28:36, 28:36] = np.int16(nodule_hu + (depth - 20) * 10)

    img = sitk.GetImageFromArray(volume)
    img.SetOrigin((-32.0, -32.0, -40.0))
    img.SetSpacing((1.0, 1.0, 2.0))
    mhd_path = target_dir / f"{series_uid}.mhd"
    sitk.WriteImage(img, str(mhd_path))
    return mhd_path, target_dir / f"{series_uid}.raw"


def _write_subset9_zip_and_csvs(tmp_path: Path) -> Path:
    """Build subset9.zip (protagonist + decoy + failure) and companion LUNA16 CSVs."""
    archive_dir = tmp_path / "archives"
    archive_dir.mkdir(parents=True)
    staging_src = tmp_path / "zip_src" / "subset9"
    p_mhd, p_raw = _write_synthetic_scan(staging_src, PROTAG_UID, nodule_hu=200)
    f_mhd, f_raw = _write_synthetic_scan(staging_src, FAILURE_UID, nodule_hu=-150)

    with zipfile.ZipFile(archive_dir / "subset9.zip", "w") as zf:
        zf.write(p_mhd, arcname=f"subset9/{p_mhd.name}")
        zf.write(p_raw, arcname=f"subset9/{p_raw.name}")
        zf.writestr(
            f"subset9/{DECOY_UID}.mhd",
            f"ObjectType = Image\nElementDataFile = {DECOY_UID}.raw\n",
        )
        zf.writestr(f"subset9/{DECOY_UID}.raw", b"corrupt-decoy-never-read")
        zf.write(f_mhd, arcname=f"subset9/{f_mhd.name}")
        zf.write(f_raw, arcname=f"subset9/{f_raw.name}")

    (archive_dir / "candidates_V2.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,class\n"
        f"{PROTAG_UID},0.0,0.0,0.0,1\n"
        f"{DECOY_UID},1.0,1.0,1.0,0\n"
        f"{FAILURE_UID},0.0,0.0,0.0,1\n",
        encoding="utf-8",
    )
    (archive_dir / "annotations.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,diameter_mm\n"
        f"{PROTAG_UID},0.0,0.0,0.0,6.39203287\n"
        f"{FAILURE_UID},0.0,0.0,0.0,4.997750194\n",
        encoding="utf-8",
    )
    return archive_dir


def _write_json_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    """Write synthetic Act I manifest.json and locked eval_test.json fixtures."""
    act1_manifest = tmp_path / "act1_manifest.json"
    act1_manifest.write_text(
        json.dumps(
            {
                "protagonist": {
                    "series_uid": PROTAG_UID,
                    "subset": "subset9",
                    "annotation_xyz_mm": [0.0, 0.0, 0.0],
                    "matched_candidate_xyz_mm": [0.0, 0.0, 0.0],
                }
            }
        ),
        encoding="utf-8",
    )
    eval_test = tmp_path / "eval_test.json"
    eval_test.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "split": "test",
                "final_test": True,
                "checkpoint": {
                    "run_name": "2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1",
                    "epoch": 21,
                },
                "data": {"scans": 3},
                "chosen_threshold": {
                    "value": 0.8744633793830872,
                    "source": "validation:eval_val.json",
                },
                "protagonist": {
                    "candidates_total": 513,
                    "positives": 9,
                    "false_positives_at_threshold": 8,
                    "act1_nodule": {
                        "diameter_mm": 6.39203287,
                        "found": True,
                        "max_score": 0.948961615562439,
                    },
                },
                "failure_case": {
                    "kind": "false_negative",
                    "selection_rule": "largest_missed_nodule_within_v2_ceiling",
                    "scan_ordinal": 2,
                    "diameter_mm": 4.997750194,
                    "center_xyz_mm": [0.0, 0.0, 0.0],
                    "matched_positive_candidates": 1,
                    "max_score": 0.3268353044986725,
                    "threshold": 0.8744633793830872,
                },
            }
        ),
        encoding="utf-8",
    )
    return act1_manifest, eval_test


def _build_subset9_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create subset9.zip, CSVs, Act I manifest, eval_test, and an empty data dir."""
    archive_dir = _write_subset9_zip_and_csvs(tmp_path)
    act1_manifest, eval_test = _write_json_fixtures(tmp_path)
    return archive_dir, act1_manifest, eval_test, tmp_path / "data_empty"


def _assert_crop_outputs(output_dir: Path, prefix: str) -> None:
    """Validate (1, 32, 48, 48) float32 crop, 384x48 atlas PNG, and 48x48 center PNG."""
    crop_4d = np.load(output_dir / f"{prefix}_crop.npy")
    assert crop_4d.shape == (1, 32, 48, 48)
    assert crop_4d.dtype == np.float32
    assert float(crop_4d.min()) >= -1000.0 and float(crop_4d.max()) <= 1000.0

    atlas = Image.open(output_dir / f"{prefix}_crop_atlas.png")
    assert atlas.mode == "L" and atlas.size == (384, 48)
    atlas_arr = np.asarray(atlas)
    for idx, depth_idx in enumerate(act2_mod.ATLAS_DEPTH_INDICES):
        tile = atlas_arr[:, idx * 48 : (idx + 1) * 48]
        expected = act2_mod.extract_nodule_crop.__globals__["window_hu_to_uint8"](
            crop_4d[0, depth_idx], -1000.0, 1000.0
        )
        assert np.array_equal(tile, expected)

    center = Image.open(output_dir / f"{prefix}_crop_center.png")
    assert center.mode == "L" and center.size == (48, 48)
    expected_center = act2_mod.extract_nodule_crop.__globals__["window_hu_to_uint8"](
        crop_4d[0, 16], -1000.0, 1000.0
    )
    assert np.array_equal(np.asarray(center), expected_center)


def test_export_act2_assets_selective_zip_scores_manifest_and_deidentification(
    tmp_path, monkeypatch
):
    """Exports both subset9 crops via selective zip extraction with strict de-identification."""
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    archive_dir, act1_manifest, eval_test, empty_data = _build_subset9_fixture(tmp_path)
    empty_data.mkdir()
    output_dir = tmp_path / "act2_crops_out"

    exit_code = act2_mod.main(
        [
            "--data-dir", str(empty_data),
            "--archive-dir", str(archive_dir),
            "--eval-test", str(eval_test),
            "--act1-manifest", str(act1_manifest),
            "--output-dir", str(output_dir),
        ]
    )
    assert exit_code == 0
    assert list(output_dir.rglob("*.mhd")) == []
    assert list(output_dir.rglob("*.raw")) == []

    _assert_crop_outputs(output_dir, "beat07_protagonist")
    _assert_crop_outputs(output_dir, "beat08_failure")

    deck_text = (output_dir / "act2_crops.json").read_text(encoding="utf-8")
    for uid in (PROTAG_UID, FAILURE_UID, DECOY_UID):
        assert uid not in deck_text
    assert "series_uid" not in deck_text

    deck = json.loads(deck_text)
    assert deck["protagonist"]["score"] == pytest.approx(0.948961615562439)
    assert deck["protagonist"]["found"] is True
    assert deck["failure_case"]["score"] == pytest.approx(0.3268353044986725)
    assert deck["failure_case"]["found"] is False
    assert deck["failure_case"]["scan_ordinal"] == 2

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["act"] == 2
    assert manifest["protagonist"]["series_uid"] == PROTAG_UID
    assert manifest["failure_case"]["series_uid"] == FAILURE_UID
    assert len(manifest["assets"]) == 7
    for entry in manifest["assets"]:
        assert entry["size_bytes"] == (output_dir / entry["file"]).stat().st_size

    summary = act2_mod.format_export_summary(manifest, output_dir)
    for uid in (PROTAG_UID, FAILURE_UID, DECOY_UID):
        assert uid not in summary


def test_export_act2_assets_rejects_mismatched_annotation_coordinates(
    tmp_path, monkeypatch
):
    """Cross-verification fails fast if scan_ordinal does not match annotations.csv."""
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    archive_dir, act1_manifest, eval_test, empty_data = _build_subset9_fixture(tmp_path)
    empty_data.mkdir()

    bad_test = json.loads(eval_test.read_text(encoding="utf-8"))
    bad_test["failure_case"]["center_xyz_mm"] = [99.0, 99.0, 99.0]
    bad_path = tmp_path / "bad_eval_test.json"
    bad_path.write_text(json.dumps(bad_test), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match failure_case coordinates"):
        act2_mod.export_act2_assets(
            act2_mod.Act2ExportConfig(
                data_dir=empty_data,
                archive_dir=archive_dir,
                output_dir=tmp_path / "out",
                eval_test_path=bad_path,
                act1_manifest_path=act1_manifest,
            )
        )
