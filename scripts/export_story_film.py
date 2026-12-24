#!/usr/bin/env python3
"""Export the assets of the film layer (`presentation/assets/story/film/`).

* ``light.webp``: soft shadow and ambient light for the coarse chest volume, baked offline so
  the browser can light the real scan like a photograph.
* ``detail_hu.webp`` / ``detail_light.webp``: a high-resolution block around the protagonist
  nodule for close-ups, with its own baked light.
* ``land.png``: the nodule's slice with 16-bit Hounsfield values, used as a landscape.
* ``film.json``: sizes, windows and positions.

Run ``export_story_volume.py`` first: it leaves the denoised scan in ``--data-dir``. No
``series_uid`` is written.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import SimpleITK as sitk
from export_story_volume import MANIFEST, REPO_ROOT, lung_display_mask, save_webp, tile_atlas, window8
from PIL import Image
from scipy import ndimage

from pulmonary_cad.utils.provenance import get_git_info, utc_now_iso, write_json_atomic

DETAIL_MM = 0.72
DETAIL_SIZE = (128, 144, 144)  # index, row, col
LIGHT_FACTOR = 2  # light is baked at half the volume's resolution
# Directions point from the body to the light, as (index, row, col). Rows grow towards the back.
KEY = (0.62, -0.62, 0.48)


def smoothstep(low: float, high: float, values: np.ndarray) -> np.ndarray:
    """GLSL ``smoothstep``, so baked light matches what the shader draws."""
    t = np.clip((values - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def vessel_density(hu01: np.ndarray, lung01: np.ndarray) -> np.ndarray:
    """Opacity of lung vessels; the same curve as in ``story/src/film/chest.js``."""
    return lung01 * smoothstep(0.20, 0.42, hu01)


def bone_density(hu01: np.ndarray, lung01: np.ndarray) -> np.ndarray:
    """Opacity of bone; the same curve as in ``story/src/film/chest.js``."""
    return (1 - lung01) * smoothstep(0.76, 0.95, hu01)


def transmittance(density: np.ndarray, direction: Sequence[float], strength: float, reach: int = 0) -> np.ndarray:
    """Share of light that arrives from ``direction``: march slice by slice along its main axis.

    ``reach`` limits how many slices can cast a shadow (0 means all of them).
    """
    axis = int(np.argmax(np.abs(direction)))
    moved = np.moveaxis(density, axis, 0)
    if direction[axis] > 0:
        moved = moved[::-1]
    others = [direction[i] / abs(direction[axis]) for i in range(3) if i != axis]
    length = math.sqrt(1 + sum(o * o for o in others))
    fade = 1.0 if reach == 0 else math.exp(-1.0 / reach)
    depth = np.zeros_like(moved[0])
    out = np.empty_like(moved)
    for i, layer in enumerate(moved):
        # Light reached the previous layer one step back along the ray.
        depth = ndimage.shift(depth, [-o for o in others], order=1, mode="nearest") * fade
        out[i] = np.exp(-strength * depth)
        depth = depth + layer * length
    if direction[axis] > 0:
        out = out[::-1]
    return np.moveaxis(out, 0, axis)


def ambient(density: np.ndarray, strength: float, reach: int) -> np.ndarray:
    """Average light from 14 directions around each voxel, for soft contact shadows."""
    faces = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if abs(a) + abs(b) + abs(c) == 1]
    corners = [(a, b * 0.98, c * 0.96) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
    return np.mean([transmittance(density, d, strength, reach) for d in (*faces, *corners)], axis=0)


def bake(hu01: np.ndarray, lung01: np.ndarray) -> np.ndarray:
    """``(3, index, row, col)``: key light through vessels, key light through everything, ambient."""
    half = [slice(None, None, LIGHT_FACTOR)] * 3
    vessels = ndimage.uniform_filter(vessel_density(hu01, lung01), LIGHT_FACTOR)[tuple(half)]
    bones = ndimage.uniform_filter(bone_density(hu01, lung01), LIGHT_FACTOR)[tuple(half)]
    key = transmittance(vessels, KEY, 1.1)
    both = transmittance(vessels + 0.8 * bones, KEY, 1.1)
    soft = ambient(vessels + 0.6 * bones, 0.9, 7)
    return np.stack([key, both, soft])


def save_light(path: Path, light: np.ndarray, columns: int) -> dict:
    """One RGB atlas: red key/vessels, green key/all, blue ambient."""
    rgb = np.stack([tile_atlas(window8(channel, 0, 1), columns) for channel in light], axis=-1)
    save_webp(path, rgb, 82)
    return {"shape_irc": list(light.shape[1:]), "columns": columns}


def resample_block(source: np.ndarray, center: Sequence[float], spacing: np.ndarray, order: int) -> np.ndarray:
    """``DETAIL_SIZE`` block of ``DETAIL_MM`` voxels centred on a voxel coordinate."""
    axes = [(np.arange(n) - n / 2 + 0.5) * DETAIL_MM / s + c for n, s, c in zip(DETAIL_SIZE, spacing, center)]
    grid = np.meshgrid(*axes, indexing="ij")
    return ndimage.map_coordinates(source, grid, order=order, mode="nearest")


def export_detail(out: Path, hu_a: np.ndarray, inside: np.ndarray, scan: dict) -> dict:
    """High-resolution block around the nodule: red HU, green lung mask; and its light."""
    spacing = np.array(scan["spacing_xyz_mm"])[::-1]
    center = scan["nodule"]["center_irc"]
    smooth = ndimage.gaussian_filter(np.clip(hu_a, -1000, 600).astype(np.float32), 0.55 / spacing)
    hu01 = np.clip((resample_block(smooth, center, spacing, 3) + 1000) / 1600, 0, 1)
    mask = ndimage.gaussian_filter(inside.astype(np.float32), 0.7 / spacing)
    lung01 = np.clip(resample_block(mask, center, spacing, 1), 0, 1)
    columns = 16
    rgb = np.stack([tile_atlas(window8(v, 0, 1), columns) for v in (hu01, lung01, np.zeros_like(hu01))], axis=-1)
    save_webp(out / "detail_hu.webp", rgb, 84)
    light = save_light(out / "detail_light.webp", bake(hu01, lung01), columns)
    return {"shape_irc": list(DETAIL_SIZE), "columns": columns, "voxel_mm": DETAIL_MM, "center_irc": center, "light": light}


def export_land(out: Path, hu_slice: np.ndarray) -> dict:
    """16-bit Hounsfield values of one slice in the red (high) and green (low) bytes of a PNG."""
    low, high = -3024.0, 3071.0
    padding = hu_slice < -2000
    # Carry the measured values past the edge of the field of view, then drop to the filler
    # value over a few pixels, so the edge is a clean cliff and not a staircase.
    nearest = ndimage.distance_transform_edt(padding, return_distances=False, return_indices=True)
    measured = ndimage.gaussian_filter(hu_slice.astype(np.float32)[tuple(nearest)], 0.85)
    outside = np.clip(ndimage.gaussian_filter(padding.astype(np.float32), 1.6) * 1.6 - 0.3, 0, 1)
    smooth = measured * (1 - outside) + low * outside
    code = np.round((np.clip(smooth, low, high) - low) / (high - low) * 65535).astype(np.uint32)
    rgb = np.stack([code >> 8, code & 255, np.zeros_like(code)], axis=-1).astype(np.uint8)
    Image.fromarray(rgb).save(out / "land.png", optimize=True)
    return {"size": list(hu_slice.shape), "hu_window": [low, high], "slice_max": float(hu_slice.max())}


def quiet_slices(scan: dict) -> list[int]:
    """Exported slices that do not touch any annotated nodule."""
    step = scan["spacing_xyz_mm"][2]
    busy = [(n["center_irc"][0], n["diameter_mm"] / 2 / step + 1.5) for n in scan["annotated_nodules"]]
    return [i for i in scan["slices"]["indices"] if all(abs(i - center) > reach for center, reach in busy)]


def widest_gap_filler(chosen: list[int], free: Sequence[int]) -> int:
    """The free slice closest to the middle of the widest gap that still has one."""
    for low, high in sorted(zip(chosen, chosen[1:]), key=lambda pair: pair[0] - pair[1]):
        inside = [i for i in free if low < i < high]
        if inside:
            return min(inside, key=lambda i: abs(i - (low + high) / 2))
    raise ValueError("not enough slices without a nodule")


def choose_films(scan: dict, count: int) -> list[int]:
    """``count`` spread-out slices of the exported stack; only one shows an annotated nodule."""
    hero = scan["nodule"]["center_irc"][0]
    free = quiet_slices(scan)
    targets = [t for t in np.linspace(26, 232, count) if abs(t - hero) > 6]
    chosen = sorted({min(free, key=lambda i: abs(i - t)) for t in targets} | {hero})
    while len(chosen) < count:
        chosen = sorted([*chosen, widest_gap_filler(chosen, [i for i in free if i not in chosen])])
    return chosen


def main(argv: Sequence[str] | None = None) -> int:
    """Export every film asset for the protagonist scan."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--story-dir", type=Path, default=REPO_ROOT / "presentation" / "assets" / "story")
    args = parser.parse_args(argv)
    out = args.story_dir / "film"
    out.mkdir(parents=True, exist_ok=True)
    scan = json.loads((args.story_dir / "scan.json").read_text(encoding="utf-8"))
    hero = json.loads(MANIFEST.read_text(encoding="utf-8"))["protagonist"]
    uid = hero["series_uid"]
    raw_a = sitk.GetArrayFromImage(sitk.ReadImage(str(args.data_dir / hero["subset"] / f"{uid}.mhd")))
    lung_a = sitk.GetArrayFromImage(sitk.ReadImage(str(args.data_dir / "seg-lungs-LUNA16" / f"{uid}.mhd")))
    inside = lung_display_mask(lung_a)
    quiet_a = np.load(args.data_dir / "quiet_hu.npy").astype(np.float32)  # from export_story_volume.py

    spacing = np.array(scan["spacing_xyz_mm"])[::-1]
    zoom = spacing / scan["volume"]["voxel_mm"]
    smooth = ndimage.gaussian_filter(quiet_a, 0.45 / zoom)
    hu01 = (ndimage.zoom(smooth, zoom, order=1) + 1000) / 1600
    lung01 = ndimage.zoom(ndimage.gaussian_filter(inside.astype(np.float32), 0.45 / zoom), zoom, order=1)

    films = choose_films(scan, 20)
    payload = {
        "schema_version": 1,
        "created_utc": utc_now_iso(),
        "git": get_git_info(),
        "light": save_light(out / "light.webp", bake(hu01, lung01), 16),
        "detail": export_detail(out, quiet_a, inside, scan),
        "land": {**export_land(out, raw_a[hero["center_irc"][0]]), "slice": hero["center_irc"][0]},
        "films": films,
    }
    write_json_atomic(out / "film.json", payload)
    for path in sorted(out.iterdir()):
        print(f"{path.name:20s} {path.stat().st_size / 1024:8.0f} KiB")
    print("films", films)
    return 0


if __name__ == "__main__":
    sys.exit(main())
