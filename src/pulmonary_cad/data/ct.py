"""CT scan loading, Hounsfield Unit clipping, and 3D candidate patch extraction."""

from __future__ import annotations

import glob
import logging
import os
from typing import Sequence

import numpy as np
import SimpleITK as sitk

from pulmonary_cad.config import get_luna_data_dir
from pulmonary_cad.data.coordinates import IrcTuple, XyzTuple, xyz2irc

log = logging.getLogger(__name__)


class Ct:
    """In-memory representation of a single 3D chest CT volume."""

    def __init__(self, series_uid: str, data_dir: str | None = None) -> None:
        base_dir = data_dir if data_dir is not None else get_luna_data_dir()
        pattern = os.path.join(base_dir, "subset*", f"{series_uid}.mhd")
        mhd_list = glob.glob(pattern)
        if not mhd_list:
            raise FileNotFoundError(
                f"CT scan {series_uid!r} not found matching {pattern!r}. "
                "Verify LUNA_DATA_DIR and ensure the relevant subset archive is extracted."
            )

        ct_mhd = sitk.ReadImage(mhd_list[0])
        ct_a = np.array(sitk.GetArrayFromImage(ct_mhd), dtype=np.float32)
        ct_a.clip(-1000, 1000, ct_a)

        self.series_uid = series_uid
        self.hu_a = ct_a
        self.origin_xyz = XyzTuple(*ct_mhd.GetOrigin())
        self.vxSize_xyz = XyzTuple(*ct_mhd.GetSpacing())
        self.direction_a = np.array(ct_mhd.GetDirection()).reshape(3, 3)

    def getRawCandidate(
        self,
        center_xyz: Sequence[float] | XyzTuple,
        width_irc: Sequence[int],
    ) -> tuple[np.ndarray, IrcTuple]:
        """Extract a 3D Hounsfield Unit sub-volume centered around ``center_xyz``.

        Parameters
        ----------
        center_xyz:
            Candidate center in patient coordinates ``(x, y, z)`` in mm.
        width_irc:
            Desired crop dimensions ``(depth, height, width)`` in voxels,
            such as ``(32, 48, 48)``.

        Returns
        -------
        tuple[np.ndarray, IrcTuple]
            The cropped 3D float32 array and the converted candidate center in
            integer voxel coordinates ``(index, row, col)``.
        """
        center_irc = xyz2irc(
            center_xyz,
            self.origin_xyz,
            self.vxSize_xyz,
            self.direction_a,
        )

        slice_list = []
        for axis, center_val in enumerate(center_irc):
            start_ndx = int(round(center_val - width_irc[axis] / 2))
            end_ndx = int(start_ndx + width_irc[axis])

            assert 0 <= center_val < self.hu_a.shape[axis], repr(
                [
                    self.series_uid,
                    center_xyz,
                    self.origin_xyz,
                    self.vxSize_xyz,
                    center_irc,
                    axis,
                ]
            )

            if start_ndx < 0:
                log.debug(
                    "Crop starts before CT array bounds for %s (%s): center=%s shape=%s width=%s",
                    self.series_uid,
                    center_xyz,
                    center_irc,
                    self.hu_a.shape,
                    width_irc,
                )
                start_ndx = 0
                end_ndx = min(int(width_irc[axis]), self.hu_a.shape[axis])

            if end_ndx > self.hu_a.shape[axis]:
                log.debug(
                    "Crop extends past CT array bounds for %s (%s): center=%s shape=%s width=%s",
                    self.series_uid,
                    center_xyz,
                    center_irc,
                    self.hu_a.shape,
                    width_irc,
                )
                end_ndx = self.hu_a.shape[axis]
                start_ndx = max(0, int(self.hu_a.shape[axis] - width_irc[axis]))

            slice_list.append(slice(start_ndx, end_ndx))

        ct_chunk = self.hu_a[tuple(slice_list)]
        return ct_chunk, center_irc
