"""2D orthogonal and axial slice visualization for 3D CT nodule candidates."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from pulmonary_cad.data.datasets import CandidateInfoTuple, LunaDataset, getCt

CLIM = (-1000.0, 300.0)


def findPositiveSamples(
    start_ndx: int = 0,
    limit: int = 100,
) -> list[CandidateInfoTuple]:
    """Scan ``LunaDataset`` metadata and return up to ``limit`` positive nodules."""
    ds = LunaDataset()

    positive_sample_list: list[CandidateInfoTuple] = []
    for sample_tup in ds.candidateInfo_list[start_ndx:]:
        if sample_tup.isNodule_bool:
            print(len(positive_sample_list), sample_tup)
            positive_sample_list.append(sample_tup)

        if len(positive_sample_list) >= limit:
            break

    return positive_sample_list


def showCandidate(
    series_uid: str,
    batch_ndx: int | None = None,
    **kwargs: Any,
) -> Figure:
    """Render full-CT orthogonal slices and zoomed candidate slices.

    Returns the created Matplotlib ``Figure`` so the caller controls display
    (for example ``plt.show()`` under ``%matplotlib inline``).
    """
    ds = LunaDataset(series_uid=series_uid, **kwargs)
    pos_list = [i for i, x in enumerate(ds.candidateInfo_list) if x.isNodule_bool]

    if batch_ndx is None:
        if pos_list:
            batch_ndx = pos_list[0]
        else:
            print("Warning: no positive samples found; using first negative sample.")
            batch_ndx = 0

    ct = getCt(series_uid)
    ct_t, pos_t, series_uid, center_irc = ds[batch_ndx]
    ct_a = ct_t[0].numpy()
    print(
        f"series_uid={series_uid} batch_ndx={batch_ndx} "
        f"is_nodule={bool(pos_t[1])} pos_list={pos_list}"
    )

    fig = plt.figure(figsize=(30, 50))

    group_list = [
        [9, 11, 13],
        [15, 16, 17],
        [19, 21, 23],
    ]
    n_rows = len(group_list) + 2

    def _add_slice_subplot(position: int, title: str, image_2d, invert_y: bool = False) -> None:
        ax = fig.add_subplot(n_rows, 3, position)
        ax.set_title(title, fontsize=30)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontsize(20)
        ax.imshow(image_2d, clim=CLIM, cmap="gray")
        if invert_y:
            ax.invert_yaxis()

    center_i, center_r, center_c = (int(center_irc[0]), int(center_irc[1]), int(center_irc[2]))

    _add_slice_subplot(1, f"index {center_i}", ct.hu_a[center_i])
    _add_slice_subplot(2, f"row {center_r}", ct.hu_a[:, center_r], invert_y=True)
    _add_slice_subplot(3, f"col {center_c}", ct.hu_a[:, :, center_c], invert_y=True)

    _add_slice_subplot(4, f"index {center_i}", ct_a[ct_a.shape[0] // 2])
    _add_slice_subplot(5, f"row {center_r}", ct_a[:, ct_a.shape[1] // 2], invert_y=True)
    _add_slice_subplot(6, f"col {center_c}", ct_a[:, :, ct_a.shape[2] // 2], invert_y=True)

    for row, index_list in enumerate(group_list):
        for col, index in enumerate(index_list):
            _add_slice_subplot(
                row * 3 + col + 7,
                f"slice {index}",
                ct_a[index],
            )

    fig.tight_layout()
    return fig
