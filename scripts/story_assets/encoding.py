"""CT array extraction, HU windowing, atlas rendering, and Beat 02 JSON encoding."""

from __future__ import annotations

import json
import os
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import SimpleITK as sitk
from PIL import Image

from pulmonary_cad.data.coordinates import xyz2irc
from pulmonary_cad.data.ct import Ct
from pulmonary_cad.data.datasets import (
    CandidateInfoTuple,
    _get_raw_cache,
    _get_raw_candidate_fn,
    getCt,
    getCtRawCandidate,
    get_raw_cache_scope,
)
from story_assets.selection import ProtagonistSelection
from story_assets.staging import StagedScan

DEFAULT_WIDTH_IRC = (32, 48, 48)
ATLAS_DEPTH_INDICES = (2, 6, 10, 14, 18, 22, 26, 30)
CLIPPED_HU_WINDOW = (-1000.0, 1000.0)


def _clear_pipeline_caches() -> None:
    """Clear in-process CT and diskcache handles so staging directories stay isolated."""
    getCt.cache_clear()
    _get_raw_cache.cache_clear()
    _get_raw_candidate_fn.cache_clear()


@contextmanager
def _isolated_luna_env(scan_root: Path, cache_dir: Path) -> Iterator[None]:
    """Point ``LUNA_DATA_DIR`` and ``LUNA_CACHE_DIR`` to temporary paths and restore cleanly."""
    prev_data = os.environ.get("LUNA_DATA_DIR")
    prev_cache = os.environ.get("LUNA_CACHE_DIR")
    os.environ["LUNA_DATA_DIR"] = str(scan_root)
    os.environ["LUNA_CACHE_DIR"] = str(cache_dir)
    cache_scope = get_raw_cache_scope()
    _clear_pipeline_caches()
    try:
        yield
    finally:
        _get_raw_cache(str(cache_dir), cache_scope).close()
        _clear_pipeline_caches()
        if prev_data is None:
            os.environ.pop("LUNA_DATA_DIR", None)
        else:
            os.environ["LUNA_DATA_DIR"] = prev_data
        if prev_cache is None:
            os.environ.pop("LUNA_CACHE_DIR", None)
        else:
            os.environ["LUNA_CACHE_DIR"] = prev_cache


def extract_nodule_crop(
    series_uid: str,
    center_xyz: tuple[float, float, float],
    staged: StagedScan,
    temp_cache_dir: Path,
) -> dict:
    """Extract a ``(32, 48, 48)`` clipped HU crop and geometry for one nodule center."""
    with _isolated_luna_env(staged.scan_root, temp_cache_dir):
        ct = Ct(series_uid, data_dir=str(staged.scan_root))
        center_irc = xyz2irc(
            center_xyz,
            ct.origin_xyz,
            ct.vxSize_xyz,
            ct.direction_a,
        )
        crop_3d, crop_irc = getCtRawCandidate(
            series_uid,
            center_xyz,
            DEFAULT_WIDTH_IRC,
        )

    if crop_irc != center_irc:
        raise AssertionError(f"Crop center mismatch: {crop_irc} != {center_irc}")
    if tuple(crop_3d.shape) != DEFAULT_WIDTH_IRC:
        raise AssertionError(f"Expected crop shape {DEFAULT_WIDTH_IRC}, got {crop_3d.shape}")

    return {
        "crop_3d": np.ascontiguousarray(crop_3d, dtype=np.float32),
        "center_irc": center_irc,
        "ct_shape_irc": [int(dim) for dim in ct.hu_a.shape],
        "voxel_spacing_xyz": [float(v) for v in ct.vxSize_xyz],
        "origin_xyz": [float(v) for v in ct.origin_xyz],
    }


def extract_scan_arrays(
    selection: ProtagonistSelection,
    staged: StagedScan,
    temp_cache_dir: Path,
) -> dict:
    """Read raw unclipped HU strictly for Beat 04(a), and use ``Ct``/``getCtRawCandidate`` elsewhere."""
    sitk_img = sitk.ReadImage(str(staged.mhd_path))
    raw_hu_a = np.array(sitk.GetArrayFromImage(sitk_img), dtype=np.float32)
    true_hu_range = (float(np.min(raw_hu_a)), float(np.max(raw_hu_a)))

    with _isolated_luna_env(staged.scan_root, temp_cache_dir):
        ct = Ct(selection.series_uid, data_dir=str(staged.scan_root))
        center_irc = xyz2irc(
            selection.matched_candidate_xyz,
            ct.origin_xyz,
            ct.vxSize_xyz,
            ct.direction_a,
        )
        crop_3d, crop_irc = getCtRawCandidate(
            selection.series_uid,
            selection.matched_candidate_xyz,
            DEFAULT_WIDTH_IRC,
        )

    if crop_irc != center_irc:
        raise AssertionError(f"Crop center mismatch: {crop_irc} != {center_irc}")
    if tuple(crop_3d.shape) != DEFAULT_WIDTH_IRC:
        raise AssertionError(f"Expected crop shape {DEFAULT_WIDTH_IRC}, got {crop_3d.shape}")

    return {
        "raw_slice": raw_hu_a[center_irc.index].copy(),
        "clipped_slice": ct.hu_a[center_irc.index].copy(),
        "crop_3d": np.ascontiguousarray(crop_3d, dtype=np.float32),
        "center_irc": center_irc,
        "true_hu_range": true_hu_range,
        "ct_shape_irc": [int(dim) for dim in ct.hu_a.shape],
        "voxel_spacing_xyz": [float(v) for v in ct.vxSize_xyz],
        "origin_xyz": [float(v) for v in ct.origin_xyz],
    }


def window_hu_to_uint8(hu_slice: np.ndarray, min_hu: float, max_hu: float) -> np.ndarray:
    """Linearly map ``[min_hu, max_hu]`` Hounsfield Units to 8-bit ``[0, 255]``."""
    span = float(max_hu - min_hu)
    if span <= 0.0:
        return np.zeros(hu_slice.shape, dtype=np.uint8)
    clipped = np.clip(hu_slice.astype(np.float64, copy=False), min_hu, max_hu)
    return np.rint(((clipped - min_hu) / span) * 255.0).astype(np.uint8)


def _save_grayscale_png(array_u8: np.ndarray, output_path: Path) -> None:
    """Write a native-resolution 8-bit grayscale lossless PNG."""
    Image.fromarray(array_u8, mode="L").save(output_path, format="PNG", optimize=True)


def _build_crop_atlas(crop_3d: np.ndarray) -> np.ndarray:
    """Compose 8 evenly spaced axial crop slices horizontally into a ``48 x 384`` uint8 atlas."""
    tiles = [
        window_hu_to_uint8(crop_3d[depth_idx], *CLIPPED_HU_WINDOW)
        for depth_idx in ATLAS_DEPTH_INDICES
    ]
    return np.concatenate(tiles, axis=1)


def build_haystack_payload(
    scan_candidates: Sequence[CandidateInfoTuple],
    protagonist_xyz: tuple[float, float, float],
    seed: int,
    max_negatives: int,
) -> dict:
    """Build deterministic Beat 02 candidate JSON without ``series_uid``."""
    positives = sorted(
        (c for c in scan_candidates if c.isNodule_bool),
        key=lambda item: item.center_xyz,
    )
    negatives = sorted(
        (c for c in scan_candidates if not c.isNodule_bool),
        key=lambda item: item.center_xyz,
    )
    sampled_negatives = (
        sorted(random.Random(seed).sample(negatives, max_negatives), key=lambda item: item.center_xyz)
        if len(negatives) > max_negatives
        else negatives
    )
    rows = [
        [float(c.center_xyz[0]), float(c.center_xyz[1]), float(c.center_xyz[2]), 1]
        for c in positives
    ] + [
        [float(c.center_xyz[0]), float(c.center_xyz[1]), float(c.center_xyz[2]), 0]
        for c in sampled_negatives
    ]
    return {
        "schema_version": 1,
        "coordinate_system": "patient_lps_mm",
        "columns": ["coordX", "coordY", "coordZ", "class"],
        "seed": seed,
        "max_negatives": max_negatives,
        "full_scan_counts": {
            "total": len(positives) + len(negatives),
            "positives": len(positives),
            "negatives": len(negatives),
        },
        "exported_counts": {
            "total": len(rows),
            "positives": len(positives),
            "negatives": len(sampled_negatives),
        },
        "protagonist_candidate_xyz": [float(v) for v in protagonist_xyz],
        "candidates": rows,
    }


def write_crop_files(
    output_dir: Path,
    prefix: str,
    crop_3d: np.ndarray,
) -> dict[str, Path]:
    """Write 8-slice PNG atlas, center axial PNG, and float32 ``.npy`` for one crop."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "atlas": output_dir / f"{prefix}_crop_atlas.png",
        "center": output_dir / f"{prefix}_crop_center.png",
        "npy": output_dir / f"{prefix}_crop.npy",
    }
    _save_grayscale_png(_build_crop_atlas(crop_3d), paths["atlas"])
    center_depth = crop_3d.shape[0] // 2
    _save_grayscale_png(
        window_hu_to_uint8(crop_3d[center_depth], *CLIPPED_HU_WINDOW),
        paths["center"],
    )
    crop_4d = np.ascontiguousarray(crop_3d[np.newaxis, ...], dtype=np.float32)
    np.save(paths["npy"], crop_4d)
    return paths


def write_asset_files(
    output_dir: Path,
    extraction: dict,
    haystack_payload: dict,
) -> dict[str, Path]:
    """Write all Beat 02/04/06 image, JSON, and reference ``.npy`` files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "raw": output_dir / "beat04_hu_raw.png",
        "clipped": output_dir / "beat04_hu_clipped.png",
        "atlas": output_dir / "beat06_crop_atlas.png",
        "npy": output_dir / "beat06_crop.npy",
        "haystack": output_dir / "beat02_candidates.json",
    }
    _save_grayscale_png(
        window_hu_to_uint8(extraction["raw_slice"], *extraction["true_hu_range"]),
        paths["raw"],
    )
    _save_grayscale_png(
        window_hu_to_uint8(extraction["clipped_slice"], *CLIPPED_HU_WINDOW),
        paths["clipped"],
    )
    _save_grayscale_png(_build_crop_atlas(extraction["crop_3d"]), paths["atlas"])
    crop_4d = np.ascontiguousarray(extraction["crop_3d"][np.newaxis, ...], dtype=np.float32)
    np.save(paths["npy"], crop_4d)
    paths["haystack"].write_text(
        json.dumps(haystack_payload, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return paths
