"""Tests for candidates_V2.csv configuration, cache isolation, and dataset sanity checks."""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

import pulmonary_cad.config as config_mod
from pulmonary_cad.config import (
    CANDIDATES_CSV_FILENAME,
    get_candidates_csv_filename,
    get_luna_data_dir,
)
from pulmonary_cad.data import (
    LEGACY_FLOAT32_CACHE_SCOPES,
    RAW_CACHE_SCOPE,
    getCache,
    getCandidateInfoList,
    getCt,
    getCtRawCandidate,
    get_raw_cache_scope,
)
from pulmonary_cad.data.datasets import _get_raw_cache, _get_raw_candidate_fn

EXPECTED_CANDIDATES_HEADER = ["seriesuid", "coordX", "coordY", "coordZ", "class"]
EXPECTED_V2_ROWS = 754_975
EXPECTED_V2_POSITIVES = 1_557
EXPECTED_V2_SERIES = 888

EXPECTED_ANNOTATIONS_ROWS = 1_186
EXPECTED_ANNOTATIONS_SERIES = 601
EXPECTED_DIAMETER_MIN_MM = 3.2534
EXPECTED_DIAMETER_MEDIAN_MM = 6.4336
EXPECTED_DIAMETER_MAX_MM = 32.2700


@dataclass(frozen=True)
class CsvCounts:
    """Summary counts read from a LUNA16 candidates CSV."""

    header: list[str]
    total_rows: int
    positive_rows: int
    distinct_series: int


def read_candidates_counts(csv_path: Path) -> CsvCounts:
    """Count rows, class=1 positives, and distinct series in a candidates CSV."""
    total_rows = 0
    positive_rows = 0
    series_uids: set[str] = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        for row in reader:
            total_rows += 1
            series_uids.add(row[0])
            if int(row[4]) == 1:
                positive_rows += 1
    return CsvCounts(
        header=header,
        total_rows=total_rows,
        positive_rows=positive_rows,
        distinct_series=len(series_uids),
    )


def assert_candidates_v2_sanity(
    csv_path: Path,
    expected_rows: int = EXPECTED_V2_ROWS,
    expected_positives: int = EXPECTED_V2_POSITIVES,
    expected_series: int = EXPECTED_V2_SERIES,
) -> CsvCounts:
    """Print and assert expected LUNA16 candidates_V2.csv schema and counts."""
    counts = read_candidates_counts(csv_path)
    print(
        f"{csv_path.name}: rows={counts.total_rows:,}, "
        f"class=1={counts.positive_rows:,}, series={counts.distinct_series:,}"
    )
    assert counts.header == EXPECTED_CANDIDATES_HEADER, (
        f"Unexpected header in {csv_path}: {counts.header!r} != {EXPECTED_CANDIDATES_HEADER!r}"
    )
    assert counts.total_rows == expected_rows, (
        f"Row count mismatch in {csv_path}: got {counts.total_rows:,}, expected {expected_rows:,}"
    )
    assert counts.positive_rows == expected_positives, (
        f"Positive count mismatch in {csv_path}: "
        f"got {counts.positive_rows:,}, expected {expected_positives:,}"
    )
    assert counts.distinct_series == expected_series, (
        f"Distinct series mismatch in {csv_path}: "
        f"got {counts.distinct_series:,}, expected {expected_series:,}"
    )
    return counts


def assert_annotations_sanity(csv_path: Path) -> None:
    """Print and assert expected LUNA16 annotations.csv counts and diameter range."""
    diameters: list[float] = []
    series_uids: set[str] = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            series_uids.add(row["seriesuid"])
            diameters.append(float(row["diameter_mm"]))
    d_min = min(diameters)
    d_med = statistics.median(diameters)
    d_max = max(diameters)
    print(
        f"{csv_path.name}: rows={len(diameters):,}, series={len(series_uids):,}, "
        f"diameter_mm=(min={d_min:.4f}, median={d_med:.4f}, max={d_max:.4f})"
    )
    assert len(diameters) == EXPECTED_ANNOTATIONS_ROWS
    assert len(series_uids) == EXPECTED_ANNOTATIONS_SERIES
    assert d_min == pytest.approx(EXPECTED_DIAMETER_MIN_MM, abs=1e-3)
    assert d_med == pytest.approx(EXPECTED_DIAMETER_MEDIAN_MM, abs=1e-3)
    assert d_max == pytest.approx(EXPECTED_DIAMETER_MAX_MM, abs=1e-3)


def _write_two_version_fixture(data_dir: Path) -> str:
    """Create one synthetic CT scan plus distinct V1 and V2 candidate CSVs."""
    subset_dir = data_dir / "subset0"
    subset_dir.mkdir(parents=True, exist_ok=True)
    series_uid = "synth_v2_scan_001"

    img = sitk.Image([48, 48, 32], sitk.sitkInt16)
    img.SetOrigin((0.0, 0.0, 0.0))
    img.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(img, str(subset_dir / f"{series_uid}.mhd"))

    (data_dir / "annotations.csv").write_text(
        f"seriesuid,coordX,coordY,coordZ,diameter_mm\n{series_uid},24.0,24.0,16.0,8.0\n",
        encoding="utf-8",
    )
    (data_dir / "candidates.csv").write_text(
        f"seriesuid,coordX,coordY,coordZ,class\n{series_uid},24.0,24.0,16.0,1\n",
        encoding="utf-8",
    )
    (data_dir / "candidates_V2.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,class\n"
        f"{series_uid},24.0,24.0,16.0,1\n"
        f"{series_uid},20.0,24.0,16.0,0\n"
        f"{series_uid},16.0,24.0,16.0,0\n",
        encoding="utf-8",
    )
    return series_uid


def test_default_candidates_csv_constant_and_env_override(monkeypatch):
    """Default candidate CSV is candidates_V2.csv while V1 remains selectable."""
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    assert CANDIDATES_CSV_FILENAME == "candidates_V2.csv"
    assert get_candidates_csv_filename() == "candidates_V2.csv"

    monkeypatch.setenv("LUNA_CANDIDATES_CSV", "candidates.csv")
    assert get_candidates_csv_filename() == "candidates.csv"

    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    monkeypatch.setattr(config_mod, "CANDIDATES_CSV_FILENAME", "candidates.csv")
    assert get_candidates_csv_filename() == "candidates.csv"

    monkeypatch.setenv("LUNA_CANDIDATES_CSV", "../candidates.csv")
    with pytest.raises(ValueError, match="plain filename"):
        get_candidates_csv_filename()


def test_candidate_list_lru_cache_isolates_v1_and_v2(tmp_path, monkeypatch):
    """Switching between V1 and V2 never serves a stale candidate list from lru_cache."""
    _write_two_version_fixture(tmp_path)
    monkeypatch.setenv("LUNA_DATA_DIR", str(tmp_path))
    getCandidateInfoList.cache_clear()

    monkeypatch.setenv("LUNA_CANDIDATES_CSV", "candidates.csv")
    v1_list = getCandidateInfoList()
    assert len(v1_list) == 1

    # Switch to V2 without clearing cache: must load the 3 V2 rows, not stale V1.
    monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
    v2_list = getCandidateInfoList()
    assert len(v2_list) == 3
    assert sum(item.isNodule_bool for item in v2_list) == 1

    # Switching back to V1 still returns the V1 list.
    monkeypatch.setenv("LUNA_CANDIDATES_CSV", "candidates.csv")
    assert len(getCandidateInfoList()) == 1
    getCandidateInfoList.cache_clear()


def test_raw_disk_cache_scope_isolates_v1_v2_and_legacy(tmp_path, monkeypatch):
    """V2 disk cache lives in a distinct scope and ignores legacy/V1 cached values."""
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    series_uid = _write_two_version_fixture(data_dir)
    monkeypatch.setenv("LUNA_DATA_DIR", str(data_dir))
    monkeypatch.setenv("LUNA_CACHE_DIR", str(cache_dir))

    v2_scope = get_raw_cache_scope("candidates_V2.csv")
    v1_scope = get_raw_cache_scope("candidates.csv")
    assert v2_scope == f"{RAW_CACHE_SCOPE}__candidates_V2"
    assert v1_scope == f"{RAW_CACHE_SCOPE}__candidates"
    assert v2_scope not in LEGACY_FLOAT32_CACHE_SCOPES
    assert v1_scope not in LEGACY_FLOAT32_CACHE_SCOPES
    assert len({*LEGACY_FLOAT32_CACHE_SCOPES, v1_scope, v2_scope}) == (
        len(LEGACY_FLOAT32_CACHE_SCOPES) + 2
    )

    # Pre-populate legacy float32 scopes with sentinel directories to ensure no reuse.
    for legacy_scope in LEGACY_FLOAT32_CACHE_SCOPES:
        legacy_cache = getCache(legacy_scope, cache_dir=str(cache_dir))
        legacy_cache.set("sentinel", "stale_float32")
        legacy_cache.close()

    getCt.cache_clear()
    _get_raw_cache.cache_clear()
    _get_raw_candidate_fn.cache_clear()
    try:
        monkeypatch.delenv("LUNA_CANDIDATES_CSV", raising=False)
        chunk, _center = getCtRawCandidate(series_uid, (24.0, 24.0, 16.0), (8, 8, 8))
        assert chunk.shape == (8, 8, 8)
        assert np.all(chunk == 0.0)
        assert (cache_dir / v2_scope).is_dir()
        assert not (cache_dir / v1_scope).exists()
    finally:
        _get_raw_cache(str(cache_dir), v2_scope).close()
        getCt.cache_clear()
        _get_raw_cache.cache_clear()
        _get_raw_candidate_fn.cache_clear()


def test_sanity_checker_fails_loudly_on_mismatch(tmp_path):
    """Sanity check passes on exact counts and raises loudly when counts differ."""
    csv_path = tmp_path / "candidates_V2.csv"
    csv_path.write_text(
        "seriesuid,coordX,coordY,coordZ,class\n"
        "uid_1,1.0,2.0,3.0,1\n"
        "uid_1,4.0,5.0,6.0,0\n"
        "uid_2,7.0,8.0,9.0,0\n",
        encoding="utf-8",
    )
    counts = assert_candidates_v2_sanity(
        csv_path,
        expected_rows=3,
        expected_positives=1,
        expected_series=2,
    )
    assert counts.total_rows == 3

    with pytest.raises(AssertionError, match="Row count mismatch"):
        assert_candidates_v2_sanity(
            csv_path,
            expected_rows=4,
            expected_positives=1,
            expected_series=2,
        )


def test_real_luna16_candidates_v2_sanity():
    """Verify real LUNA16 candidates_V2.csv (and annotations.csv) when present on disk."""
    data_dir = Path(get_luna_data_dir())
    candidates_path = data_dir / CANDIDATES_CSV_FILENAME
    if not candidates_path.is_file():
        pytest.skip(f"Real LUNA16 data not present at {candidates_path}")

    assert_candidates_v2_sanity(candidates_path)

    annotations_path = data_dir / "annotations.csv"
    if annotations_path.is_file():
        assert_annotations_sanity(annotations_path)
