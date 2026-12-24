#!/usr/bin/env python3
"""Export the real protagonist CT scan for the story deck (`presentation/assets/story/`).

Writes a downsampled volume and an axial slice stack as WebP atlases, the full-resolution
nodule crop, and ``scan.json`` with every number the deck shows about this scan. The scan is
the pre-registered protagonist from ``presentation/assets/act-1/manifest.json``. No
``series_uid`` is written.

Needs ``annotations.csv``, ``subset9/<scan>.mhd`` and ``seg-lungs-LUNA16/<scan>.mhd`` in
``--data-dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import SimpleITK as sitk
from PIL import Image
from scipy import ndimage

from pulmonary_cad.data.coordinates import xyz2irc
from pulmonary_cad.data.masks import AnnotationTuple, buildNoduleMask, getAnnotationsByUid
from pulmonary_cad.utils.provenance import get_git_info, utc_now_iso, write_json_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "presentation" / "assets" / "act-1" / "manifest.json"
CROP_IRC = (32, 48, 48)
LUNG_LABELS = (3, 4)  # left and right lung in seg-lungs-LUNA16; 5 is the trachea
# A loop of bowel under the left lung that LUNA16's lung mask labels as lung in this scan:
# centre and half-axes in voxels (index, row, col). Hidden in the 3D view only.
BOWEL_IRC = ((64, 216, 380), (38, 58, 56))
# Two flat streaks left by the heartbeat between neighbouring slices, next to the heart. They
# are motion, not anatomy. Hidden in the 3D view only.
STREAKS_IRC = (((116, 252, 338), (7, 26, 26)), ((93, 198, 345), (7, 44, 36)))
HU_EDGES = np.arange(-3050, 3101, 50)


def window8(hu_a: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map HU ``[low, high]`` linearly to ``uint8`` 0-255."""
    return np.round((np.clip(hu_a, low, high) - low) / (high - low) * 255).astype(np.uint8)


def tile_atlas(stack_a: np.ndarray, columns: int) -> np.ndarray:
    """Lay ``(n, rows, cols)`` tiles out in rows of ``columns``."""
    n, rows, cols = stack_a.shape
    lines = math.ceil(n / columns)
    padded = np.zeros((lines * columns, rows, cols), dtype=stack_a.dtype)
    padded[:n] = stack_a
    grid = padded.reshape(lines, columns, rows, cols)
    return grid.transpose(0, 2, 1, 3).reshape(lines * rows, columns * cols)


def save_webp(path: Path, image_a: np.ndarray, quality: int) -> None:
    """Save a grey or RGB image as WebP."""
    Image.fromarray(image_a).save(path, quality=quality, method=6)


def in_ellipsoid(shape: Sequence[int], center: Sequence[int], half: Sequence[int]) -> np.ndarray:
    """Boolean mask of an axis-aligned ellipsoid given in voxels."""
    grids = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g - c) / h) ** 2 for g, c, h in zip(grids, center, half)) <= 1


def lung_display_mask(lung_a: np.ndarray) -> np.ndarray:
    """Lungs pulled in by about 3 mm, so resampling cannot blend in the dense tissue next to them.

    Display only: the pipeline itself never uses a lung mask.
    """
    inside = ndimage.binary_erosion(np.isin(lung_a, LUNG_LABELS), iterations=3)
    return inside & ~in_ellipsoid(inside.shape, *BOWEL_IRC)


def clear_lung_noise(hu_a: np.ndarray, inside: np.ndarray, spacing_irc: np.ndarray, nodule_mask: np.ndarray) -> np.ndarray:
    """Quieten scanner noise between the vessels, so it does not render as solid streaks.

    Display only. A structure is kept when, after light smoothing, it is connected to something
    clearly denser than lung; annotated nodules are always kept. Everything else inside the
    lung is levelled to at most the density of quiet lung tissue.
    """
    smooth = ndimage.gaussian_filter(hu_a, 0.9 / spacing_irc)
    near = ndimage.binary_dilation(inside, iterations=1)
    labels, _ = ndimage.label((smooth > -690) & near)
    strong = np.unique(labels[(smooth > -430) & near])
    keep = np.isin(labels, strong[strong > 0]) | ndimage.binary_dilation(nodule_mask, iterations=1)
    for center, half in STREAKS_IRC:
        keep &= ~in_ellipsoid(keep.shape, center, half)
    soft = np.clip(ndimage.gaussian_filter(ndimage.binary_dilation(keep, iterations=1).astype(np.float32), 0.8), 0, 1)
    quiet = np.minimum(ndimage.gaussian_filter(hu_a, 2.0 / spacing_irc), -800)
    return np.where(near, soft * hu_a + (1 - soft) * quiet, hu_a)


def export_volume(out: Path, hu_a: np.ndarray, inside: np.ndarray, sizes_mm: tuple[np.ndarray, float]) -> dict:
    """Isotropic volume: red = HU ``[-1000, 600]``, green = soft lung mask, as two grey atlases.

    ``sizes_mm`` is the scan's voxel size (index, row, col) and the exported voxel size.
    """
    spacing_irc, voxel_mm = sizes_mm
    zoom = spacing_irc / voxel_mm
    sigma = 0.45 / zoom
    hu_small = ndimage.zoom(ndimage.gaussian_filter(np.clip(hu_a, -1000, 600).astype(np.float32), sigma), zoom, order=1)
    mask_small = ndimage.zoom(ndimage.gaussian_filter(inside.astype(np.float32), sigma), zoom, order=1)
    columns = 16
    save_webp(out / "volume_hu.webp", tile_atlas(window8(hu_small, -1000, 600), columns), 72)
    save_webp(out / "volume_lung.webp", tile_atlas(window8(mask_small, 0, 1), columns), 60)
    shape = [int(v) for v in hu_small.shape]
    return {"shape_irc": shape, "columns": columns, "voxel_mm": voxel_mm, "hu_window": [-1000, 600]}


def export_slices(out: Path, hu_a: np.ndarray, step: int, size: int) -> dict:
    """Every ``step``-th axial slice in a lung window, for the scroll-through beat."""
    indices = list(range(2, hu_a.shape[0], step))
    zoom = size / hu_a.shape[1]
    stack = np.stack([ndimage.zoom(hu_a[i].astype(np.float32), zoom, order=1) for i in indices])
    save_webp(out / "slices.webp", tile_atlas(window8(stack, -1000, 400), 10), 62)
    return {"indices": indices, "columns": 10, "size": size, "hu_window": [-1000, 400]}


def crop_bounds(center: Sequence[int], shape: Sequence[int]) -> tuple[slice, ...]:
    """The same bounds as ``Ct.getRawCandidate`` for a crop fully inside the scan."""
    starts = [int(round(c - w / 2)) for c, w in zip(center, CROP_IRC)]
    if any(s < 0 or s + w > n for s, w, n in zip(starts, CROP_IRC, shape)):
        raise ValueError("the protagonist crop must lie inside the scan")
    return tuple(slice(s, s + w) for s, w in zip(starts, CROP_IRC))


def scan_facts(raw_a: np.ndarray, mask_a: np.ndarray, protagonist: dict[str, Any]) -> dict[str, Any]:
    """Every number the deck prints about this scan."""
    counts, _ = np.histogram(raw_a, bins=HU_EDGES)
    return {
        "shape_irc": list(raw_a.shape),
        "voxels_total": int(raw_a.size),
        "crop_voxels": int(np.prod(CROP_IRC)),
        "hu_min": int(raw_a.min()),
        "hu_max": int(raw_a.max()),
        "voxels_below_minus_1000": int((raw_a < -1000).sum()),
        "voxels_above_1000": int((raw_a > 1000).sum()),
        "nodule_ball_voxels": int(mask_a.sum()),
        "nodule_ball_slices": int(mask_a.any(axis=(1, 2)).sum()),
        "histogram": {"edges": HU_EDGES.tolist(), "counts": counts.tolist()},
        "spacing_xyz_mm": protagonist["voxel_spacing_xyz_mm"],
        "origin_xyz_mm": protagonist["origin_xyz_mm"],
        "nodule": {
            "annotation_xyz_mm": protagonist["annotation_xyz_mm"],
            "candidate_xyz_mm": protagonist["matched_candidate_xyz_mm"],
            "center_irc": protagonist["center_irc"],
            "diameter_mm": protagonist["diameter_mm"],
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Export all assets for the protagonist scan."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "presentation" / "assets" / "story")
    parser.add_argument("--voxel-mm", type=float, default=1.45)
    args = parser.parse_args(argv)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    protagonist = manifest["protagonist"]
    uid = protagonist["series_uid"]
    image = sitk.ReadImage(str(args.data_dir / protagonist["subset"] / f"{uid}.mhd"))
    raw_a = sitk.GetArrayFromImage(image)
    lung_a = sitk.GetArrayFromImage(sitk.ReadImage(str(args.data_dir / "seg-lungs-LUNA16" / f"{uid}.mhd")))
    spacing_irc = np.array(image.GetSpacing())[::-1]
    direction_a = np.array(image.GetDirection()).reshape(3, 3)

    annotations = getAnnotationsByUid(str(args.data_dir))[uid]
    hero = AnnotationTuple(tuple(protagonist["annotation_xyz_mm"]), protagonist["diameter_mm"])
    hero_mask = buildNoduleMask(raw_a.shape, [hero], image.GetOrigin(), image.GetSpacing(), direction_a)

    all_mask = buildNoduleMask(raw_a.shape, annotations, image.GetOrigin(), image.GetSpacing(), direction_a)
    inside = lung_display_mask(lung_a)
    quiet_a = clear_lung_noise(np.clip(raw_a, -1000, 600).astype(np.float32), inside, spacing_irc, all_mask)

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.data_dir / "quiet_hu.npy", quiet_a.astype(np.float16))
    crop = np.clip(raw_a[crop_bounds(protagonist["center_irc"], raw_a.shape)], -1000, 1000)
    save_webp(args.out / "crop.webp", tile_atlas(window8(crop, -1000, 400), 8), 90)
    facts = {
        "schema_version": 1,
        "created_utc": utc_now_iso(),
        "git": get_git_info(),
        "source": "LUNA16 subset9, Act I protagonist scan",
        "dataset_scans": manifest["selection_rule"]["total_distinct_series"],
        **scan_facts(raw_a, hero_mask, protagonist),
        "annotated_nodules": [
            {
                "center_irc": list(xyz2irc(a.center_xyz, image.GetOrigin(), image.GetSpacing(), direction_a)),
                "diameter_mm": a.diameter_mm,
            }
            for a in annotations
        ],
        "volume": export_volume(args.out, quiet_a, inside, (spacing_irc, args.voxel_mm)),
        "slices": export_slices(args.out, raw_a, step=2, size=400),
        "crop": {"shape_irc": list(CROP_IRC), "columns": 8, "hu_window": [-1000, 400]},
    }
    write_json_atomic(args.out / "scan.json", facts)
    for path in sorted(args.out.iterdir()):
        print(f"{path.name:20s} {path.stat().st_size / 1024:8.0f} KiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
