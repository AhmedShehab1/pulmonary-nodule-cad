"""Slice dataset for 2D nodule segmentation (task S2).

One sample is a stack of 7 neighbouring CT slices (3 above, the middle slice, 3 below)
cropped to 96 x 96, plus the S1 nodule mask of the middle slice, same crop:

* image: ``(7, 96, 96)`` float32 HU values, clipped to ``[-1000, 1000]`` by ``Ct``
* mask:  ``(1, 96, 96)`` float32, 1 inside a nodule and 0 elsewhere

Sampling follows the S2 decisions:

* 1 in ``pos_every`` samples (default 3) is centred on an annotated nodule; the rest
  are taken at random places in the scan, so the U-Net also learns "no nodule".
* During training the 96 x 96 crop is taken at a random offset inside a cached
  128 x 128 window, so a nodule is not always in the middle of its crop.
* Scans are split with the classifier's patient-level rule (``_split_by_series``),
  so both models hold out the same scans.

Windows are cached on disk (gzip ``FanoutCache``), like the classifier's candidate
patches, because one sample needs 7 slices of a scan that may not be in memory.
"""

from __future__ import annotations

import functools
import logging
import random
from typing import NamedTuple, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from pulmonary_cad.config import get_luna_cache_dir
from pulmonary_cad.data.cache import getCache
from pulmonary_cad.data.coordinates import xyz2irc
from pulmonary_cad.data.datasets import (
    _split_by_series,
    assert_no_heldout_series,
    getCandidateInfoList,
    getCt,
    getSeriesSubsetMap,
)
from pulmonary_cad.data.masks import getAnnotationsByUid, getCtMask

log = logging.getLogger(__name__)

CONTEXT_SLICES = 3  # slices on each side of the middle one: 3 + 1 + 3 = 7 channels
CROP_SIZE = 96  # side of the crop the U-Net sees; divisible by 16 for 4 pooling levels
CHUNK_SIZE = 128  # side of the cached window the crop is taken from
# Bump the version when getCtMask changes (for example a new HU trim), so old
# cached mask windows are not reused.
SEG_CACHE_SCOPE = "luna_seg_chunks_v1"


class SegSampleTuple(NamedTuple):
    """Where one sample is taken: a scan, its middle slice and the window centre."""

    series_uid: str
    slice_ndx: int
    center_rc: tuple[int, int]
    has_nodule: bool


class SeriesSegInfo(NamedTuple):
    """What the sampler needs to know about one scan, without loading it again."""

    series_uid: str
    shape_irc: tuple[int, int, int]
    nodule_centers_irc: tuple[tuple[int, int, int], ...]


def _validate_positive_int(value: int, name: str) -> None:
    """Raise ``ValueError`` if ``value`` is not a strictly positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_non_negative_int(value: int, name: str) -> None:
    """Raise ``ValueError`` if ``value`` is not an integer of 0 or more."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def getWindowSliceIndices(
    slice_ndx: int,
    slice_count: int,
    context_slices: int = CONTEXT_SLICES,
) -> list[int]:
    """Return the slice indices of the window around ``slice_ndx``.

    Slices past the top or bottom of the scan repeat the edge slice, so slice 1
    of a scan gives ``[0, 0, 0, 1, 2, 3, 4]``.
    """
    _validate_positive_int(slice_count, "slice_count")
    _validate_non_negative_int(context_slices, "context_slices")
    if not 0 <= slice_ndx < slice_count:
        raise ValueError(f"slice_ndx must be in [0, {slice_count}), got {slice_ndx!r}")
    return [
        min(max(i, 0), slice_count - 1)
        for i in range(slice_ndx - context_slices, slice_ndx + context_slices + 1)
    ]


def _window_start(center: int, size: int, length: int) -> int:
    """First index of a ``size``-long window around ``center`` that stays inside ``length``."""
    return min(max(center - size // 2, 0), length - size)


def extractSegChunk(
    hu_a: np.ndarray,
    mask_a: np.ndarray,
    slice_ndx: int,
    center_rc: Sequence[int],
    context_slices: int = CONTEXT_SLICES,
    size: int = CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut a ``size`` x ``size`` window from a scan and its mask.

    Returns the image window ``(2 * context_slices + 1, size, size)`` float32 and the
    mask of the middle slice ``(size, size)`` bool. The window is moved inwards when
    ``center_rc`` is too close to the scan's edge, so it never leaves the scan.
    """
    if hu_a.ndim != 3 or mask_a.shape != hu_a.shape:
        raise ValueError(
            f"hu_a must be 3D and mask_a the same shape, got {hu_a.shape} and {mask_a.shape}"
        )
    _validate_positive_int(size, "size")
    if len(center_rc) != 2:
        raise ValueError(f"center_rc must have 2 entries (row, col), got {len(center_rc)}")
    slice_count, rows, cols = hu_a.shape
    if size > rows or size > cols:
        raise ValueError(f"size {size} does not fit a {rows} x {cols} slice")

    indices = getWindowSliceIndices(slice_ndx, slice_count, context_slices)
    r0 = _window_start(int(center_rc[0]), size, rows)
    c0 = _window_start(int(center_rc[1]), size, cols)
    image_a = np.ascontiguousarray(hu_a[indices, r0 : r0 + size, c0 : c0 + size], dtype=np.float32)
    window_mask_a = np.ascontiguousarray(mask_a[slice_ndx, r0 : r0 + size, c0 : c0 + size], dtype=bool)
    return image_a, window_mask_a


def cropSample(
    image_a: np.ndarray,
    mask_a: np.ndarray,
    offset_rc: Sequence[int],
    size: int = CROP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Take the ``size`` x ``size`` crop starting at ``offset_rc`` from a cached window."""
    _validate_positive_int(size, "size")
    rows, cols = mask_a.shape
    r0, c0 = int(offset_rc[0]), int(offset_rc[1])
    if not (0 <= r0 <= rows - size and 0 <= c0 <= cols - size):
        raise ValueError(
            f"offset_rc {tuple(offset_rc)} does not fit a {size} crop in a {rows} x {cols} window"
        )
    return image_a[:, r0 : r0 + size, c0 : c0 + size], mask_a[r0 : r0 + size, c0 : c0 + size]


@functools.lru_cache(maxsize=4)
def _get_seg_cached_fns(cache_dir: str):
    cache = getCache(SEG_CACHE_SCOPE, cache_dir=cache_dir)

    @cache.memoize(name="pulmonary_cad.data.seg_datasets.getSeriesSegInfo", typed=True)
    def _fetch_series_info(series_uid: str) -> SeriesSegInfo:
        ct = getCt(series_uid)
        centers = tuple(
            tuple(int(v) for v in xyz2irc(a.center_xyz, ct.origin_xyz, ct.vxSize_xyz, ct.direction_a))
            for a in getAnnotationsByUid().get(series_uid, [])
        )
        inside = tuple(
            c for c in centers if all(0 <= v < n for v, n in zip(c, ct.hu_a.shape))
        )
        return SeriesSegInfo(series_uid, tuple(int(n) for n in ct.hu_a.shape), inside)

    @cache.memoize(name="pulmonary_cad.data.seg_datasets.getCtSegChunk", typed=True)
    def _fetch_chunk(
        series_uid: str,
        slice_ndx: int,
        center_rc: tuple[int, int],
        context_slices: int,
        size: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        ct = getCt(series_uid)
        return extractSegChunk(ct.hu_a, getCtMask(ct), slice_ndx, center_rc, context_slices, size)

    return _fetch_series_info, _fetch_chunk


def getSeriesSegInfo(series_uid: str) -> SeriesSegInfo:
    """Return a scan's shape and its nodule centres (voxels), cached on disk."""
    fetch_info, _ = _get_seg_cached_fns(get_luna_cache_dir())
    return fetch_info(series_uid)


def getCtSegChunk(
    series_uid: str,
    slice_ndx: int,
    center_rc: Sequence[int],
    context_slices: int = CONTEXT_SLICES,
    size: int = CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the cached image window and middle-slice mask (see ``extractSegChunk``)."""
    _, fetch_chunk = _get_seg_cached_fns(get_luna_cache_dir())
    return fetch_chunk(
        series_uid, int(slice_ndx), (int(center_rc[0]), int(center_rc[1])), context_slices, size
    )


def getSegSeriesList(val_stride: int = 0, isValSet_bool: bool | None = None) -> list[str]:
    """Return the scans on disk, sorted, on one side of the classifier's patient split.

    Uses ``_split_by_series`` on the same candidate list as ``LunaDataset``, so with the
    same ``val_stride`` the segmentation and classifier models hold out the same scans.
    Raises ``HeldOutLeakError`` if a held-out test scan (subset9) is on disk.
    """
    _validate_non_negative_int(val_stride, "val_stride")
    candidates = getCandidateInfoList()
    assert_no_heldout_series(candidates, getSeriesSubsetMap(), "segmentation dataset")
    if isValSet_bool:
        if val_stride == 0:
            raise ValueError("val_stride must be positive for the validation set")
        candidates = _split_by_series(candidates, val_stride, is_val=True)
    elif val_stride > 0:
        candidates = _split_by_series(candidates, val_stride, is_val=False)
    return sorted({c.series_uid for c in candidates})


def _random_negatives(
    info: SeriesSegInfo,
    count: int,
    seed: int,
    chunk_size: int,
) -> list[SegSampleTuple]:
    """Fixed random window centres for one scan; the same seed gives the same centres."""
    rng = random.Random(f"{seed}:{info.series_uid}")
    slice_count, rows, cols = info.shape_irc
    half = chunk_size // 2
    return [
        SegSampleTuple(
            info.series_uid,
            rng.randrange(slice_count),
            (rng.randint(half, max(half, rows - half)), rng.randint(half, max(half, cols - half))),
            False,
        )
        for _ in range(count)
    ]


class LunaSegmentationDataset(Dataset):
    """PyTorch ``Dataset`` yielding 7-slice crops and the mask of their middle slice.

    Each item is ``(image_t, mask_t, series_uid, slice_ndx)`` with ``image_t`` of shape
    ``(7, 96, 96)`` and ``mask_t`` of shape ``(1, 96, 96)``. Call ``shuffleSamples()``
    before each training epoch to draw new random crops; the validation set is fixed.
    """

    def __init__(
        self,
        val_stride: int = 0,
        isValSet_bool: bool | None = None,
        series_uid: str | None = None,
        pos_every: int = 3,
        neg_per_scan: int = 4,
        seed: int = 0,
    ) -> None:
        _validate_positive_int(pos_every, "pos_every")
        _validate_positive_int(neg_per_scan, "neg_per_scan")
        self.isValSet_bool = bool(isValSet_bool)
        self.pos_every = pos_every

        self.series_list = getSegSeriesList(val_stride, isValSet_bool)
        if series_uid:
            self.series_list = [s for s in self.series_list if s == series_uid]

        self.pos_list: list[SegSampleTuple] = []
        self.neg_pool: list[SegSampleTuple] = []
        for uid in self.series_list:
            info = getSeriesSegInfo(uid)
            self.pos_list.extend(
                SegSampleTuple(uid, i, (r, c), True) for i, r, c in info.nodule_centers_irc
            )
            self.neg_pool.extend(_random_negatives(info, neg_per_scan, seed, CHUNK_SIZE))

        self.shuffleSamples()
        log.info(
            "%r: %d %s samples from %d scans (%d nodules, %d random windows)",
            self,
            len(self.sample_list),
            "validation" if self.isValSet_bool else "training",
            len(self.series_list),
            len(self.pos_list),
            len(self.neg_pool),
        )

    def shuffleSamples(self) -> None:
        """Rebuild the epoch: every nodule once, with ``pos_every - 1`` random windows after each."""
        if not self.pos_list:
            self.sample_list = list(self.neg_pool)
            return

        pos_list = list(self.pos_list)
        neg_count = len(pos_list) * (self.pos_every - 1)
        if self.isValSet_bool:
            neg_list = [self.neg_pool[i % len(self.neg_pool)] for i in range(neg_count)]
        else:
            random.shuffle(pos_list)
            neg_list = (
                random.sample(self.neg_pool, neg_count)
                if neg_count <= len(self.neg_pool)
                else random.choices(self.neg_pool, k=neg_count)
            )

        per_pos = self.pos_every - 1
        self.sample_list = []
        for i, pos in enumerate(pos_list):
            self.sample_list.append(pos)
            self.sample_list.extend(neg_list[i * per_pos : (i + 1) * per_pos])

    def __len__(self) -> int:
        return len(self.sample_list)

    def __getitem__(self, ndx: int):
        sample = self.sample_list[ndx]
        image_a, mask_a = getCtSegChunk(sample.series_uid, sample.slice_ndx, sample.center_rc)

        margin = CHUNK_SIZE - CROP_SIZE
        if self.isValSet_bool:
            offset_rc = (margin // 2, margin // 2)
        else:
            offset_rc = (random.randint(0, margin), random.randint(0, margin))
        image_a, mask_a = cropSample(image_a, mask_a, offset_rc)

        image_t = torch.from_numpy(np.ascontiguousarray(image_a, dtype=np.float32))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask_a, dtype=np.float32)).unsqueeze(0)
        return image_t, mask_t, sample.series_uid, sample.slice_ndx
