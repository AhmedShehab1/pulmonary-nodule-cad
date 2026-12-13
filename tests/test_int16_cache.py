"""Tests for the lossless int16 HU disk-cache format and gzip compression activation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
import torch

import pulmonary_cad.data.datasets as datasets_mod
from pulmonary_cad.data import (
    Ct,
    IrcTuple,
    LunaDataset,
    decode_hu_crop,
    encode_hu_crop,
    getCache,
    getCandidateInfoList,
    getCt,
    getCtRawCandidate,
    get_raw_cache_scope,
)
from pulmonary_cad.data.datasets import _get_raw_cache, _get_raw_candidate_fn


def _clear_all_caches() -> None:
    getCandidateInfoList.cache_clear()
    getCt.cache_clear()
    _get_raw_cache.cache_clear()
    _get_raw_candidate_fn.cache_clear()


def _write_rich_hu_fixture(data_dir: Path, series_uid: str = "synth_i16_scan") -> tuple[str, tuple[float, float, float]]:
    """Write a 40x64x64 int16 CT spanning [-3024, 3071] HU with matching CSVs."""
    subset_dir = data_dir / "subset0"
    subset_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1234)
    volume = rng.integers(-1000, 1001, size=(40, 64, 64), dtype=np.int16)
    volume[0:4, :, :] = -3024
    volume[-4:, :, :] = 3071
    volume[10, 20, 20] = -1000
    volume[10, 20, 21] = 1000
    volume[20, 32, 32] = 123

    img = sitk.GetImageFromArray(volume)
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(img, str(subset_dir / f"{series_uid}.mhd"))

    center_xyz = (32.0, 32.0, 20.0)
    (data_dir / "annotations.csv").write_text(
        f"seriesuid,coordX,coordY,coordZ,diameter_mm\n"
        f"{series_uid},{center_xyz[0]},{center_xyz[1]},{center_xyz[2]},8.0\n",
        encoding="utf-8",
    )
    (data_dir / "candidates_V2.csv").write_text(
        f"seriesuid,coordX,coordY,coordZ,class\n"
        f"{series_uid},{center_xyz[0]},{center_xyz[1]},{center_xyz[2]},1\n",
        encoding="utf-8",
    )
    return series_uid, center_xyz


def test_int16_cache_returns_bit_identical_tensors_to_float32_reference(
    tmp_path, monkeypatch
):
    """Cold cache, warm disk cache, and LunaDataset match direct float32 Ct extraction."""
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    series_uid, center_xyz = _write_rich_hu_fixture(data_dir)
    monkeypatch.setenv("LUNA_DATA_DIR", str(data_dir))
    monkeypatch.setenv("LUNA_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    _clear_all_caches()

    scope = get_raw_cache_scope()
    try:
        ref_chunk, ref_center = Ct(series_uid, data_dir=str(data_dir)).getRawCandidate(
            center_xyz, (32, 48, 48)
        )
        assert ref_chunk.dtype == np.float32
        assert ref_chunk.min() == -1000.0
        assert ref_chunk.max() == 1000.0

        cold_chunk, cold_center = getCtRawCandidate(series_uid, center_xyz, (32, 48, 48))
        assert cold_chunk.dtype == np.float32
        assert cold_center == ref_center
        assert torch.equal(torch.from_numpy(cold_chunk), torch.from_numpy(ref_chunk))

        # Block Ct loading to prove the warm read comes exclusively from the int16 disk cache.
        def _forbid_ct(_uid: str):
            raise AssertionError("Warm cache read unexpectedly invoked getCt()")

        monkeypatch.setattr(datasets_mod, "getCt", _forbid_ct)
        warm_chunk, warm_center = getCtRawCandidate(series_uid, center_xyz, (32, 48, 48))
        assert warm_chunk.dtype == np.float32
        assert warm_center == ref_center
        assert torch.equal(torch.from_numpy(warm_chunk), torch.from_numpy(ref_chunk))

        dataset_tensor, _, _, _ = LunaDataset()[0]
        assert dataset_tensor.dtype == torch.float32
        assert torch.equal(dataset_tensor, torch.from_numpy(ref_chunk).unsqueeze(0))
    finally:
        _get_raw_cache(str(cache_dir), scope).close()
        _clear_all_caches()


@pytest.mark.parametrize(
    "bad_value",
    [0.5, float("nan"), 40_000.0, -40_000.0],
)
def test_encode_hu_crop_rejects_non_integer_nan_or_out_of_range(bad_value):
    """encode_hu_crop fails loudly if a float32 crop cannot be stored losslessly as int16."""
    chunk = np.zeros((4, 4, 4), dtype=np.float32)
    chunk[1, 2, 3] = bad_value
    with pytest.raises(ValueError):
        encode_hu_crop(chunk, IrcTuple(2, 2, 2))


def test_encode_decode_small_crop_mode_raw_roundtrip(tmp_path):
    """Small crops (< 32 KiB, stored inline in SQLite MODE_RAW) round-trip identically."""
    chunk = np.arange(-100, 156, dtype=np.float32).reshape((4, 8, 8))
    center = IrcTuple(12, 34, 56)
    payload = encode_hu_crop(chunk, center)

    cache = getCache("small_crop_test", cache_dir=str(tmp_path))
    try:
        cache.set("k", payload)
        restored_chunk, restored_center = decode_hu_crop(cache.get("k"))
        assert restored_chunk.dtype == np.float32
        assert restored_chunk.flags.writeable
        assert restored_center == center
        assert np.array_equal(restored_chunk, chunk)
    finally:
        cache.close()


def test_gzip_compression_engages_for_int16_crop_bytes(tmp_path, monkeypatch):
    """A realistic (32, 48, 48) mostly-air crop compresses well below 147,456 B on disk."""
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    subset_dir = data_dir / "subset0"
    subset_dir.mkdir(parents=True, exist_ok=True)
    series_uid = "mostly_air_scan"

    volume = np.full((40, 64, 64), -1000, dtype=np.int16)
    volume[18:22, 30:34, 30:34] = 50
    img = sitk.GetImageFromArray(volume)
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(img, str(subset_dir / f"{series_uid}.mhd"))

    monkeypatch.setenv("LUNA_DATA_DIR", str(data_dir))
    monkeypatch.setenv("LUNA_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    _clear_all_caches()

    scope = get_raw_cache_scope()
    try:
        chunk, _ = getCtRawCandidate(series_uid, (32.0, 32.0, 20.0), (32, 48, 48))
        assert chunk.shape == (32, 48, 48)

        val_files = list((cache_dir / scope).rglob("*.val"))
        assert len(val_files) >= 1, "Expected diskcache to spill >= 32 KiB bytes payload to .val"
        total_val_bytes = sum(path.stat().st_size for path in val_files)
        raw_int16_bytes = 32 * 48 * 48 * 2
        assert 0 < total_val_bytes < raw_int16_bytes
    finally:
        _get_raw_cache(str(cache_dir), scope).close()
        _clear_all_caches()
