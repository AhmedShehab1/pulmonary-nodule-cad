"""Tests for the held-out subset9 leak guard and explicit held-out test loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import SimpleITK as sitk

import pulmonary_cad.data.datasets as datasets_mod
from pulmonary_cad.data import (
    AugmentationConfig,
    CandidateInfoTuple,
    HELDOUT_TEST_SUBSETS,
    HeldOutLeakError,
    LunaDataset,
    getAnnotations,
    getCandidateInfoList,
    getSeriesSubsetMap,
    summarize_candidates,
)
from pulmonary_cad.data.datasets import _load_annotations


def _clear_data_caches() -> None:
    getCandidateInfoList.cache_clear()
    getSeriesSubsetMap.cache_clear()
    _load_annotations.cache_clear()


def _write_tiny_scan(subset_dir: Path, series_uid: str) -> None:
    subset_dir.mkdir(parents=True, exist_ok=True)
    image = sitk.Image([16, 16, 16], sitk.sitkInt16)
    image.SetOrigin((0.0, 0.0, 0.0))
    image.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(image, str(subset_dir / f"{series_uid}.mhd"))


def _write_subset_fixture(data_dir: Path, *, include_subset9: bool) -> dict[str, list[str]]:
    """Write synthetic LUNA16 scans under subset0 (and optionally subset9) with CSVs."""
    subset0_uids = ["scan_001", "scan_002", "scan_003"]
    subset9_uids = ["scan_901", "scan_902"]

    for uid in subset0_uids:
        _write_tiny_scan(data_dir / "subset0", uid)
    if include_subset9:
        for uid in subset9_uids:
            _write_tiny_scan(data_dir / "subset9", uid)

    all_uids = subset0_uids + subset9_uids
    ann_lines = ["seriesuid,coordX,coordY,coordZ,diameter_mm"]
    cand_lines = ["seriesuid,coordX,coordY,coordZ,class"]
    for uid in all_uids:
        ann_lines.append(f"{uid},8.0,8.0,8.0,6.0")
        cand_lines.append(f"{uid},8.0,8.0,8.0,1")
        cand_lines.append(f"{uid},4.0,4.0,4.0,0")

    (data_dir / "annotations.csv").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")
    (data_dir / "candidates_V2.csv").write_text("\n".join(cand_lines) + "\n", encoding="utf-8")
    return {"subset0": subset0_uids, "subset9": subset9_uids}


def test_subset9_on_disk_raises_in_train_val_and_default_datasets(tmp_path, monkeypatch):
    """Any non-test LunaDataset must fail loudly if subset9 is staged on disk."""
    assert HELDOUT_TEST_SUBSETS == ("subset9",)
    _write_subset_fixture(tmp_path, include_subset9=True)
    monkeypatch.setenv("LUNA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    _clear_data_caches()

    try:
        with pytest.raises(HeldOutLeakError, match="subset9"):
            LunaDataset(val_stride=10, isValSet_bool=False)
        with pytest.raises(HeldOutLeakError, match="subset9"):
            LunaDataset(val_stride=10, isValSet_bool=True)
        with pytest.raises(HeldOutLeakError, match="subset9"):
            LunaDataset()
    finally:
        _clear_data_caches()


def test_train_and_val_datasets_build_cleanly_without_subset9(tmp_path, monkeypatch):
    """Without subset9 on disk, train/val splitting and candidate summaries succeed."""
    uids = _write_subset_fixture(tmp_path, include_subset9=False)
    monkeypatch.setenv("LUNA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    _clear_data_caches()

    try:
        train_ds = LunaDataset(val_stride=2, isValSet_bool=False)
        val_ds = LunaDataset(val_stride=2, isValSet_bool=True)
        subset_map = getSeriesSubsetMap()
        annotations = getAnnotations()

        assert set(subset_map.values()) == {"subset0"}
        assert len(annotations) == len(uids["subset0"]) + len(uids["subset9"])

        train_summary = summarize_candidates(train_ds.candidateInfo_list, subset_map)
        val_summary = summarize_candidates(val_ds.candidateInfo_list, subset_map)
        assert train_summary["subsets"] == ["subset0"]
        assert val_summary["subsets"] == ["subset0"]
        assert train_summary["series_count"] + val_summary["series_count"] == 3
    finally:
        _clear_data_caches()


def test_heldout_test_dataset_isolates_subset9_and_validates_flags(tmp_path, monkeypatch):
    """heldout_test=True loads only subset9 and forbids splits, balancing, or augmentation."""
    uids = _write_subset_fixture(tmp_path, include_subset9=True)
    monkeypatch.setenv("LUNA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    _clear_data_caches()

    try:
        test_ds = LunaDataset(heldout_test=True, sortby_str="series_uid")
        loaded_uids = {c.series_uid for c in test_ds.candidateInfo_list}
        assert loaded_uids == set(uids["subset9"])
        assert len(test_ds) == 2 * len(uids["subset9"])

        with pytest.raises(ValueError, match="val_stride"):
            LunaDataset(heldout_test=True, val_stride=10)
        with pytest.raises(ValueError, match="isValSet_bool"):
            LunaDataset(heldout_test=True, isValSet_bool=True)
        with pytest.raises(ValueError, match="ratio_int"):
            LunaDataset(heldout_test=True, ratio_int=1)
        with pytest.raises(ValueError, match="augmentation"):
            LunaDataset(heldout_test=True, augmentation=AugmentationConfig(flip=True))
    finally:
        _clear_data_caches()


def test_heldout_test_dataset_raises_when_subset9_missing(tmp_path, monkeypatch):
    """Requesting heldout_test=True without subset9 staged raises FileNotFoundError."""
    _write_subset_fixture(tmp_path, include_subset9=False)
    monkeypatch.setenv("LUNA_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    _clear_data_caches()

    try:
        with pytest.raises(FileNotFoundError, match="subset9"):
            LunaDataset(heldout_test=True)
    finally:
        _clear_data_caches()


def test_monkeypatched_subset_map_triggers_heldout_guard(monkeypatch):
    """Guard catches held-out series even when candidate metadata is mocked in memory."""
    fake_candidates = [
        CandidateInfoTuple(True, 6.0, "uid_a", (1.0, 2.0, 3.0)),
        CandidateInfoTuple(False, 0.0, "uid_a", (4.0, 5.0, 6.0)),
        CandidateInfoTuple(True, 7.0, "uid_b", (1.0, 2.0, 3.0)),
        CandidateInfoTuple(False, 0.0, "uid_b", (4.0, 5.0, 6.0)),
    ]
    monkeypatch.setattr(datasets_mod, "getCandidateInfoList", lambda: fake_candidates)
    monkeypatch.setattr(
        datasets_mod, "getSeriesSubsetMap", lambda: {"uid_b": "subset9"}
    )

    with pytest.raises(HeldOutLeakError, match="1 series"):
        LunaDataset(val_stride=2, isValSet_bool=False)
    with pytest.raises(HeldOutLeakError, match="1 series"):
        LunaDataset(val_stride=2, isValSet_bool=True)
