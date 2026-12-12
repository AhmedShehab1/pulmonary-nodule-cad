"""Nodule answer masks for segmentation (task S1).

LUNA16 gives each confirmed nodule as a center (x, y, z in mm) and a diameter,
but no pixel outlines. This module turns those rows of ``annotations.csv`` into
one boolean 3D mask per CT scan: ``True`` inside a ball of the nodule's
diameter, ``False`` everywhere else. The mask has the same shape as the scan,
so ``mask[i]`` lines up with slice ``i`` of ``ct.hu_a``.

Masks are built on demand from the annotations and the scan's geometry, which
takes milliseconds, so nothing has to be stored on disk.
"""

from __future__ import annotations

import csv
import functools
import math
import os
from collections import defaultdict
from typing import TYPE_CHECKING, NamedTuple, Sequence

import numpy as np

from pulmonary_cad.config import get_luna_data_dir
from pulmonary_cad.data.coordinates import xyz2irc

if TYPE_CHECKING:
    from pulmonary_cad.data.ct import Ct


class AnnotationTuple(NamedTuple):
    """One confirmed nodule from ``annotations.csv``."""

    center_xyz: tuple[float, float, float]
    diameter_mm: float


def _validate_positive_finite(value: float, name: str) -> None:
    """Raise ``ValueError`` when ``value`` is not a finite, strictly positive number."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")


def _validate_3d(values: Sequence, name: str) -> None:
    """Raise ``ValueError`` when ``values`` does not have exactly 3 entries."""
    if len(values) != 3:
        raise ValueError(f"{name} must have 3 entries (index, row, col), got {len(values)}")


@functools.lru_cache(maxsize=2)
def _load_annotations_by_uid(data_dir: str) -> dict[str, list[AnnotationTuple]]:
    csv_path = os.path.join(data_dir, "annotations.csv")
    annotations_by_uid: dict[str, list[AnnotationTuple]] = defaultdict(list)
    with open(csv_path, newline="") as csv_file:
        reader = csv.reader(csv_file)
        next(reader)  # header: seriesuid,coordX,coordY,coordZ,diameter_mm
        for row in reader:
            center_xyz = (float(row[1]), float(row[2]), float(row[3]))
            annotations_by_uid[row[0]].append(AnnotationTuple(center_xyz, float(row[4])))
    return dict(annotations_by_uid)


def getAnnotationsByUid(data_dir: str | None = None) -> dict[str, list[AnnotationTuple]]:
    """Read ``annotations.csv`` once and group its nodules by scan id (``series_uid``)."""
    return _load_annotations_by_uid(data_dir or get_luna_data_dir())


getAnnotationsByUid.cache_clear = _load_annotations_by_uid.cache_clear


def addSphere(
    mask_a: np.ndarray,
    center_irc: Sequence[float],
    diameter_mm: float,
    vxSize_xyz: Sequence[float],
) -> np.ndarray:
    """Set to ``True`` every voxel of ``mask_a`` within ``diameter_mm / 2`` of the center.

    Distances are measured in millimetres, so the ball stays round even though
    voxels are taller than they are wide. Only a small box around the center is
    computed, and parts of the ball outside the scan are ignored.
    """
    _validate_3d(mask_a.shape, "mask_a.shape")
    _validate_3d(center_irc, "center_irc")
    _validate_positive_finite(diameter_mm, "diameter_mm")
    spacing_irc = np.asarray(vxSize_xyz, dtype=np.float64)[::-1]  # mm per voxel along I, R, C
    radius_mm = diameter_mm / 2.0

    box = []
    for center, spacing, size in zip(center_irc, spacing_irc, mask_a.shape):
        reach = radius_mm / spacing
        start = max(0, int(np.floor(center - reach)))
        stop = min(size, int(np.ceil(center + reach)) + 1)
        if start >= stop:
            return mask_a  # the ball lies completely outside the scan
        box.append(slice(start, stop))

    grids = np.ogrid[tuple(box)]
    dist2_mm = sum(((g - c) * s) ** 2 for g, c, s in zip(grids, center_irc, spacing_irc))
    mask_a[tuple(box)] |= dist2_mm <= radius_mm**2
    return mask_a


def buildNoduleMask(
    shape_irc: Sequence[int],
    annotations: Sequence[AnnotationTuple],
    origin_xyz: Sequence[float],
    vxSize_xyz: Sequence[float],
    direction_a: np.ndarray,
) -> np.ndarray:
    """Build one boolean mask for a scan: a ball of ``True`` per annotated nodule."""
    mask_a = np.zeros(tuple(shape_irc), dtype=bool)
    for annotation in annotations:
        center_irc = xyz2irc(annotation.center_xyz, origin_xyz, vxSize_xyz, direction_a)
        addSphere(mask_a, center_irc, annotation.diameter_mm, vxSize_xyz)
    return mask_a


def getCtMask(ct: Ct, data_dir: str | None = None) -> np.ndarray:
    """Return the nodule mask for an already loaded ``Ct``, same shape as ``ct.hu_a``.

    A scan with no row in ``annotations.csv`` gets an all-``False`` mask.
    """
    annotations = getAnnotationsByUid(data_dir).get(ct.series_uid, [])
    return buildNoduleMask(
        ct.hu_a.shape, annotations, ct.origin_xyz, ct.vxSize_xyz, ct.direction_a
    )