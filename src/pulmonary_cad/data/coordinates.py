"""Coordinate transforms between patient space (X, Y, Z) and CT voxel space (I, R, C)."""

from __future__ import annotations

import collections
from typing import Sequence

import numpy as np

IrcTuple = collections.namedtuple("IrcTuple", ["index", "row", "col"])
XyzTuple = collections.namedtuple("XyzTuple", ["x", "y", "z"])


def irc2xyz(
    coord_irc: Sequence[float] | IrcTuple,
    origin_xyz: Sequence[float] | XyzTuple,
    vxSize_xyz: Sequence[float] | XyzTuple,
    direction_a: np.ndarray,
) -> XyzTuple:
    """Convert voxel array coordinates ``(index, row, col)`` to patient ``(x, y, z)`` mm."""
    cri_a = np.asarray(coord_irc, dtype=np.float64)[::-1]
    origin_a = np.asarray(origin_xyz, dtype=np.float64)
    vxSize_a = np.asarray(vxSize_xyz, dtype=np.float64)
    dir_a = np.asarray(direction_a, dtype=np.float64)

    coords_xyz = (dir_a @ (cri_a * vxSize_a)) + origin_a
    return XyzTuple(*(float(c) for c in coords_xyz))


def xyz2irc(
    coord_xyz: Sequence[float] | XyzTuple,
    origin_xyz: Sequence[float] | XyzTuple,
    vxSize_xyz: Sequence[float] | XyzTuple,
    direction_a: np.ndarray,
) -> IrcTuple:
    """Convert patient coordinates ``(x, y, z)`` in mm to integer voxel ``(index, row, col)``."""
    origin_a = np.asarray(origin_xyz, dtype=np.float64)
    vxSize_a = np.asarray(vxSize_xyz, dtype=np.float64)
    coord_a = np.asarray(coord_xyz, dtype=np.float64)
    dir_a = np.asarray(direction_a, dtype=np.float64)

    cri_a = (np.linalg.inv(dir_a) @ (coord_a - origin_a)) / vxSize_a
    cri_a = np.round(cri_a)
    return IrcTuple(int(cri_a[2]), int(cri_a[1]), int(cri_a[0]))
