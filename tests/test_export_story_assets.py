"""CPU unit tests for scripts/export_story_assets.py."""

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
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_story_assets.py"


def _load_export_module():
    spec = importlib.util.spec_from_file_location("export_story_assets", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


export_mod = _load_export_module()


def _write_synthetic_mhd_pair(target_dir: Path, series_uid: str) -> tuple[Path, Path]:
    """Create a synthetic CT scan with out-of-FOV (-2048) and metal (+2400) HU values."""
    target_dir.mkdir(parents=True, exist_ok=True)
    volume = np.full((40, 64, 64), -1000, dtype=np.int16)
    volume[:, 0:4, 0:4] = -2048
    volume[:, 10:54, 10:54] = 0
    volume[:, 12:18, 12:18] = 1000
    volume[:, 46:50, 46:50] = 2400
    for depth in range(40):
        volume[depth, 28:36, 28:36] = np.int16(-600 + depth * 35)

    img = sitk.GetImageFromArray(volume)
    img.SetOrigin((-32.0, -32.0, -40.0))
    img.SetSpacing((1.0, 1.0, 2.0))
    mhd_path = target_dir / f"{series_uid}.mhd"
    sitk.WriteImage(img, str(mhd_path))
    raw_path = target_dir / f"{series_uid}.raw"
    return mhd_path, raw_path


def _write_selection_fixture(data_dir: Path) -> None:
    """Create 21 candidate series (val split: scan_00, scan_10, scan_20) and annotations."""
    data_dir.mkdir(parents=True, exist_ok=True)
    annotations_rows = [
        "seriesuid,coordX,coordY,coordZ,diameter_mm",
        "scan_01,0.0,0.0,0.0,7.0",
        "scan_00,0.0,0.0,0.0,7.0",
        "scan_10,4.0,0.0,0.0,7.5",
        "scan_10,0.0,0.0,0.0,7.5",
        "scan_20,-5.0,-5.0,-5.0,6.5",
        "scan_03,1.0,1.0,1.0,3.5",
        "scan_04,1.0,1.0,1.0,14.0",
    ]
    (data_dir / "annotations.csv").write_text("\n".join(annotations_rows) + "\n", encoding="utf-8")

    cand_rows = ["seriesuid,coordX,coordY,coordZ,class"]
    for idx in range(21):
        cand_rows.append(f"scan_{idx:02d},-10.0,-10.0,-10.0,0")

    cand_rows.extend(
        [
            "scan_00,0.0,0.0,0.0,0",
            "scan_00,2.5,0.0,0.0,1",
            "scan_01,0.0,0.0,0.0,1",
            "scan_10,1.5,0.0,0.0,1",
            "scan_10,0.2,0.0,0.0,1",
            "scan_10,4.0,0.0,0.0,1",
            "scan_20,-5.0,-5.0,-5.0,1",
        ]
    )
    for neg_idx in range(35):
        cand_rows.append(f"scan_10,{neg_idx - 17.0:.2f},5.0,-6.0,0")

    (data_dir / "candidates_V2.csv").write_text("\n".join(cand_rows) + "\n", encoding="utf-8")


def _package_subset_zips(tmp_path: Path, protagonist_uid: str) -> Path:
    """Create subset0.zip (decoys) and subset1.zip (protagonist + decoy) without extracting."""
    staging_src = tmp_path / "zip_build_src"
    mhd_path, raw_path = _write_synthetic_mhd_pair(staging_src / "subset1", protagonist_uid)

    archive_dir = tmp_path / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive_dir / "subset0.zip", "w") as zf0:
        zf0.writestr("subset0/scan_00.mhd", "ObjectType = Image\nElementDataFile = scan_00.raw\n")
        zf0.writestr("subset0/scan_00.raw", b"corrupt-decoy-never-read")

    with zipfile.ZipFile(archive_dir / "subset1.zip", "w") as zf1:
        zf1.writestr("subset1/scan_20.mhd", "ObjectType = Image\nElementDataFile = scan_20.raw\n")
        zf1.writestr("subset1/scan_20.raw", b"corrupt-decoy-never-read")
        zf1.write(mhd_path, arcname=f"subset1/{mhd_path.name}")
        zf1.write(raw_path, arcname=f"subset1/{raw_path.name}")

    return archive_dir


def _assert_beat04_images(output_dir: Path) -> None:
    """Check raw-vs-clipped 8-bit pixel intensities at native 64x64 resolution."""
    raw_img = Image.open(output_dir / "beat04_hu_raw.png")
    clipped_img = Image.open(output_dir / "beat04_hu_clipped.png")
    assert raw_img.mode == "L" and raw_img.size == (64, 64)
    assert clipped_img.mode == "L" and clipped_img.size == (64, 64)

    raw_arr = np.asarray(raw_img)
    clipped_arr = np.asarray(clipped_img)
    assert raw_arr[1, 1] == 0 and clipped_arr[1, 1] == 0
    assert raw_arr[6, 6] == round((-1000 - (-2048)) / (2400 - (-2048)) * 255)
    assert clipped_arr[6, 6] == 0
    assert clipped_arr[20, 20] == 128
    assert raw_arr[14, 14] < 255 and clipped_arr[14, 14] == 255
    assert raw_arr[48, 48] == 255 and clipped_arr[48, 48] == 255


def _assert_beat06_crop_and_atlas(output_dir: Path) -> None:
    """Check (1, 32, 48, 48) float32 reference crop and 384x48 8-slice PNG atlas."""
    crop_4d = np.load(output_dir / "beat06_crop.npy")
    assert crop_4d.shape == (1, 32, 48, 48)
    assert crop_4d.dtype == np.float32
    assert float(crop_4d.min()) >= -1000.0 and float(crop_4d.max()) <= 1000.0

    atlas_img = Image.open(output_dir / "beat06_crop_atlas.png")
    assert atlas_img.mode == "L" and atlas_img.size == (384, 48)
    atlas_arr = np.asarray(atlas_img)
    for tile_idx, depth_idx in enumerate(export_mod.ATLAS_DEPTH_INDICES):
        tile = atlas_arr[:, tile_idx * 48 : (tile_idx + 1) * 48]
        expected_tile = export_mod.window_hu_to_uint8(crop_4d[0, depth_idx], -1000.0, 1000.0)
        assert np.array_equal(tile, expected_tile)


def _assert_manifest_schema(output_dir: Path) -> None:
    """Validate manifest.json top-level fields, asset records, and exact byte sizes."""
    loaded = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 1
    assert loaded["source_script"] == "scripts/export_story_assets.py"
    assert loaded["seed"] == 42
    assert loaded["act2_failure_case"] is None
    assert len(loaded["assets"]) == 5

    required_keys = {
        "asset_id",
        "file",
        "path",
        "act",
        "beat",
        "kind",
        "series_uid",
        "source_script",
        "git_commit",
        "seed",
        "date",
        "data_files",
        "hu_window",
        "size_bytes",
        "loaded_by_deck",
        "notes",
    }
    for entry in loaded["assets"]:
        assert required_keys.issubset(entry.keys())
        assert entry["size_bytes"] == (output_dir / entry["file"]).stat().st_size


def test_protagonist_selection_val_split_v2_match_and_tiebreakers(tmp_path, monkeypatch):
    """Selection uses candidates_V2 series split, V2 box match, median distance, and tie rules."""
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    data_dir = tmp_path / "luna"
    _write_selection_fixture(data_dir)

    selection, scan_candidates = export_mod.select_protagonist(
        data_dir,
        candidates_filename="candidates_V2.csv",
        val_stride=10,
    )

    assert selection.total_series_count == 21
    assert selection.val_series_count == 3
    assert selection.total_annotations_count == 7
    assert selection.target_median_diameter_mm == pytest.approx(7.0)
    assert selection.series_uid == "scan_10"
    assert selection.diameter_mm == pytest.approx(7.5)
    assert selection.annotation_xyz == (0.0, 0.0, 0.0)
    assert selection.matched_candidate_xyz == (0.2, 0.0, 0.0)
    assert selection.matched_positive_count == 2
    assert len(scan_candidates) == 39


def test_zip_selective_extraction_and_on_disk_reuse(tmp_path):
    """Only protagonist .mhd/.raw are extracted from subset*.zip, and on-disk scans are reused."""
    archive_dir = _package_subset_zips(tmp_path, "scan_10")
    data_dir = tmp_path / "csv_only"
    data_dir.mkdir()
    extract_tmp = tmp_path / "extract_tmp"
    extract_tmp.mkdir()

    staged = export_mod.stage_protagonist_scan(
        "scan_10",
        data_dir=data_dir,
        archive_dir=archive_dir,
        temp_root=extract_tmp,
    )
    assert staged.extracted_from_zip is True
    assert staged.subset_name == "subset1"
    assert staged.subset_archive == "subset1.zip"
    assert staged.mhd_path.is_file() and staged.raw_path.is_file()
    extracted_files = sorted(p.name for p in extract_tmp.rglob("*") if p.is_file())
    assert extracted_files == ["scan_10.mhd", "scan_10.raw"]

    reused_root = tmp_path / "already_staged"
    _write_synthetic_mhd_pair(reused_root / "subset1", "scan_10")
    reused = export_mod.stage_protagonist_scan(
        "scan_10",
        data_dir=reused_root,
        archive_dir=tmp_path / "empty_archives",
        temp_root=tmp_path / "unused_tmp",
    )
    assert reused.extracted_from_zip is False
    assert reused.scan_root == reused_root
    assert reused.subset_archive == "subset1.zip"


def test_end_to_end_hu_windows_atlas_haystack_and_manifest(tmp_path, monkeypatch):
    """Verify raw-vs-clipped HU pixels, crop atlas, seeded haystack, and manifest schema."""
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    data_dir = tmp_path / "luna_data"
    _write_selection_fixture(data_dir)
    archive_dir = _package_subset_zips(tmp_path, "scan_10")
    output_dir = tmp_path / "exported_act1"

    config = export_mod.ExportConfig(
        data_dir=data_dir,
        archive_dir=archive_dir,
        output_dir=output_dir,
        seed=42,
        max_negatives=20,
        val_stride=10,
    )
    manifest = export_mod.export_story_assets(config)

    assert list(output_dir.rglob("*.mhd")) == []
    assert list(output_dir.rglob("*.raw")) == []
    assert manifest["protagonist"]["series_uid"] == "scan_10"
    assert manifest["protagonist"]["subset_archive"] == "subset1.zip"
    assert manifest["protagonist"]["true_hu_range"] == [-2048.0, 2400.0]

    _assert_beat04_images(output_dir)
    _assert_beat06_crop_and_atlas(output_dir)
    _assert_manifest_schema(output_dir)

    haystack_text = (output_dir / "beat02_candidates.json").read_text(encoding="utf-8")
    assert "scan_10" not in haystack_text
    haystack_data = json.loads(haystack_text)
    assert haystack_data["full_scan_counts"] == {"total": 39, "positives": 3, "negatives": 36}
    assert haystack_data["exported_counts"] == {"total": 23, "positives": 3, "negatives": 20}
    assert sum(row[3] == 1 for row in haystack_data["candidates"]) == 3

    repeat_dir = tmp_path / "exported_act1_repeat"
    export_mod.export_story_assets(
        export_mod.ExportConfig(
            data_dir=data_dir,
            archive_dir=archive_dir,
            output_dir=repeat_dir,
            seed=42,
            max_negatives=20,
            val_stride=10,
        )
    )
    assert (repeat_dir / "beat02_candidates.json").read_text(encoding="utf-8") == haystack_text
