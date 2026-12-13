"""Selective staging of a single LUNA16 CT scan from subset*.zip or disk."""

from __future__ import annotations

import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class StagedScan:
    """Location and provenance of the single staged protagonist CT scan."""

    scan_root: Path
    mhd_path: Path
    raw_path: Path
    subset_name: str
    subset_archive: str
    extracted_from_zip: bool


def _sorted_subset_zips(archive_dir: Path) -> list[Path]:
    """Return ``subset*.zip`` files ordered numerically (subset0..subset9)."""
    numbered: list[tuple[int, str, Path]] = []
    for path in archive_dir.glob("subset*.zip"):
        match = re.search(r"(\d+)", path.stem)
        numbered.append((int(match.group(1)) if match else 10**9, path.name, path))
    numbered.sort()
    return [entry[2] for entry in numbered]


def _parse_element_data_file(mhd_path: Path, series_uid: str) -> str:
    """Read ``ElementDataFile`` filename from a MetaIO ``.mhd`` header."""
    for line in mhd_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.strip().lower().startswith("elementdatafile"):
            _, _, value = line.partition("=")
            filename = value.strip()
            if filename:
                return PurePosixPath(filename.replace("\\", "/")).name
    return f"{series_uid}.raw"


def _find_staged_on_disk(series_uid: str, data_dir: Path) -> StagedScan | None:
    """Reuse an already-extracted protagonist ``.mhd``/``.raw`` pair when present."""
    for mhd_path in sorted(data_dir.glob(f"subset*/{series_uid}.mhd")):
        raw_path = mhd_path.parent / _parse_element_data_file(mhd_path, series_uid)
        if raw_path.is_file():
            subset_name = mhd_path.parent.name
            return StagedScan(
                scan_root=data_dir,
                mhd_path=mhd_path,
                raw_path=raw_path,
                subset_name=subset_name,
                subset_archive=f"{subset_name}.zip",
                extracted_from_zip=False,
            )
    return None


def _copy_zip_member(zf: zipfile.ZipFile, member_name: str, destination: Path) -> None:
    """Stream one member from ``zf`` directly to ``destination``."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member_name, "r") as src, open(destination, "wb") as dst:
        shutil.copyfileobj(src, dst)


def _extract_scan_from_zip(
    series_uid: str,
    zip_path: Path,
    temp_root: Path,
) -> StagedScan | None:
    """Inspect one ``subsetN.zip`` central directory and extract only ``series_uid``."""
    mhd_target = f"{series_uid}.mhd"
    with zipfile.ZipFile(zip_path, "r") as zf:
        members_by_name = {
            PurePosixPath(name.replace("\\", "/")).name: name
            for name in zf.namelist()
            if not name.endswith("/")
        }
        mhd_member = members_by_name.get(mhd_target)
        if mhd_member is None:
            return None

        subset_dir = temp_root / zip_path.stem
        mhd_dest = subset_dir / mhd_target
        _copy_zip_member(zf, mhd_member, mhd_dest)

        raw_name = _parse_element_data_file(mhd_dest, series_uid)
        raw_member = members_by_name.get(raw_name)
        if raw_member is None:
            raise FileNotFoundError(
                f"Found {mhd_target} in {zip_path.name} but companion {raw_name} is missing."
            )
        raw_dest = subset_dir / raw_name
        _copy_zip_member(zf, raw_member, raw_dest)

    return StagedScan(
        scan_root=temp_root,
        mhd_path=mhd_dest,
        raw_path=raw_dest,
        subset_name=zip_path.stem,
        subset_archive=zip_path.name,
        extracted_from_zip=True,
    )


def _list_zip_mhd_uids(zip_path: Path) -> list[str]:
    """Return sorted ``series_uid`` stems for every ``.mhd`` entry inside ``zip_path``."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        uids = {
            PurePosixPath(name.replace("\\", "/")).stem
            for name in zf.namelist()
            if not name.endswith("/") and name.lower().endswith(".mhd")
        }
    return sorted(uids)


def list_subset_series_uids(
    subset_name: str,
    data_dir: Path,
    archive_dir: Path,
) -> list[str]:
    """List sorted ``series_uid``s in ``subset_name`` from disk or ``subsetN.zip``."""
    subset_dir = data_dir / subset_name
    if subset_dir.is_dir():
        on_disk = sorted({p.stem for p in subset_dir.glob("*.mhd")})
        if on_disk:
            return on_disk

    zip_path = archive_dir / f"{subset_name}.zip"
    if zip_path.is_file():
        return _list_zip_mhd_uids(zip_path)

    raise FileNotFoundError(
        f"Subset {subset_name!r} not found under {subset_dir} or {zip_path}."
    )


def _find_in_subset_dir(
    series_uid: str,
    subset_name: str,
    data_dir: Path,
) -> StagedScan | None:
    """Reuse an already-extracted scan inside ``data_dir/subset_name`` when present."""
    mhd_path = data_dir / subset_name / f"{series_uid}.mhd"
    if not mhd_path.is_file():
        return None
    raw_path = mhd_path.parent / _parse_element_data_file(mhd_path, series_uid)
    if not raw_path.is_file():
        return None
    return StagedScan(
        scan_root=data_dir,
        mhd_path=mhd_path,
        raw_path=raw_path,
        subset_name=subset_name,
        subset_archive=f"{subset_name}.zip",
        extracted_from_zip=False,
    )


@dataclass(frozen=True)
class ScanStagingPaths:
    """Filesystem locations used to locate or selectively extract one scan."""

    data_dir: Path
    archive_dir: Path
    temp_root: Path


def stage_subset_scan(
    series_uid: str,
    subset_name: str,
    paths: ScanStagingPaths,
) -> StagedScan:
    """Locate one scan in ``subset_name`` on disk or extract only its files from zip."""
    on_disk = _find_in_subset_dir(series_uid, subset_name, paths.data_dir)
    if on_disk is not None:
        return on_disk

    zip_path = paths.archive_dir / f"{subset_name}.zip"
    if zip_path.is_file():
        staged = _extract_scan_from_zip(series_uid, zip_path, paths.temp_root)
        if staged is not None:
            return staged

    raise FileNotFoundError(
        f"Scan {series_uid!r} not found in {paths.data_dir / subset_name} or {zip_path}."
    )


def stage_protagonist_scan(
    series_uid: str,
    data_dir: Path,
    archive_dir: Path,
    temp_root: Path,
) -> StagedScan:
    """Locate the protagonist scan on disk or extract only its two files from ``subset*.zip``."""
    on_disk = _find_staged_on_disk(series_uid, data_dir)
    if on_disk is not None:
        return on_disk

    for zip_path in _sorted_subset_zips(archive_dir):
        staged = _extract_scan_from_zip(series_uid, zip_path, temp_root)
        if staged is not None:
            return staged

    raise FileNotFoundError(
        f"Protagonist scan {series_uid!r} not found under {data_dir} or {archive_dir}/subset*.zip."
    )
