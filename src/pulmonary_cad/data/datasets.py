"""LUNA16 candidate indexing, disk-cached patch retrieval, and PyTorch Dataset."""

from __future__ import annotations

import copy
import csv
import functools
import glob
import logging
import os
import random
from collections import defaultdict, namedtuple
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from pulmonary_cad.config import (
    get_candidates_csv_filename,
    get_luna_cache_dir,
    get_luna_data_dir,
)
from pulmonary_cad.data.augmentation import AugmentationConfig, augment_candidate
from pulmonary_cad.data.cache import decode_hu_crop, encode_hu_crop, getCache
from pulmonary_cad.data.coordinates import IrcTuple
from pulmonary_cad.data.ct import Ct

log = logging.getLogger(__name__)

RAW_CACHE_SCOPE = "luna_raw_candidates_i16"
LEGACY_FLOAT32_CACHE_SCOPES: tuple[str, ...] = (
    "luna_raw_candidates",
    "luna_raw_candidates__candidates_V2",
    "luna_raw_candidates__candidates",
)
HELDOUT_TEST_SUBSETS: tuple[str, ...] = ("subset9",)


class HeldOutLeakError(RuntimeError):
    """Raised when a held-out test subset series enters a non-test dataset."""


CandidateInfoTuple = namedtuple(
    "CandidateInfoTuple",
    "isNodule_bool, diameter_mm, series_uid, center_xyz",
)


def get_raw_cache_scope(candidates_filename: str | None = None) -> str:
    """Return a candidates- and format-versioned diskcache scope directory name.

    Includes the ``int16`` format prefix and configured candidates CSV stem (for
    example ``"luna_raw_candidates_i16__candidates_V2"`` vs
    ``"luna_raw_candidates_i16__candidates"``) so V1, V2, and legacy float32
    caches (:data:`LEGACY_FLOAT32_CACHE_SCOPES`) remain strictly isolated.
    """
    filename = (
        candidates_filename
        if candidates_filename is not None
        else get_candidates_csv_filename()
    )
    stem = os.path.splitext(os.path.basename(filename))[0]
    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stem)
    return f"{RAW_CACHE_SCOPE}__{safe_stem}"


@functools.lru_cache(maxsize=4)
def _load_series_subset_map(data_dir: str) -> dict[str, str]:
    """Map each on-disk ``series_uid`` to its parent subset folder (e.g. ``subset0``)."""
    mhd_files = glob.glob(os.path.join(data_dir, "subset*", "*.mhd"))
    return {
        os.path.splitext(os.path.basename(path))[0]: os.path.basename(
            os.path.dirname(path)
        )
        for path in sorted(mhd_files)
    }


def getSeriesSubsetMap() -> dict[str, str]:
    """Return a cached mapping of on-disk ``series_uid`` to subset directory name."""
    return dict(_load_series_subset_map(get_luna_data_dir()))


getSeriesSubsetMap.cache_clear = _load_series_subset_map.cache_clear


@functools.lru_cache(maxsize=4)
def _load_annotations(
    data_dir: str,
) -> dict[str, list[tuple[tuple[float, float, float], float]]]:
    """Load ``annotations.csv`` keyed by ``series_uid`` -> ``[(center_xyz, diameter_mm)]``."""
    diameter_dict: dict[str, list[tuple[tuple[float, float, float], float]]] = (
        defaultdict(list)
    )
    annotations_path = os.path.join(data_dir, "annotations.csv")
    with open(annotations_path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            series_uid = row[0]
            annotation_center_xyz = (float(row[1]), float(row[2]), float(row[3]))
            annotation_diameter_mm = float(row[4])
            diameter_dict[series_uid].append(
                (annotation_center_xyz, annotation_diameter_mm)
            )
    return dict(diameter_dict)


def getAnnotations() -> dict[str, list[tuple[tuple[float, float, float], float]]]:
    """Return LUNA16 nodule annotations keyed by ``series_uid``."""
    return {
        uid: list(items) for uid, items in _load_annotations(get_luna_data_dir()).items()
    }


getAnnotations.cache_clear = _load_annotations.cache_clear


def _match_annotation_diameter(
    candidate_center_xyz: tuple[float, float, float],
    annotations: Sequence[tuple[tuple[float, float, float], float]],
) -> float:
    """Return the first matching annotation diameter under ``|Δ| <= diameter/4`` per axis."""
    for annotation_center_xyz, annotation_diameter_mm in annotations:
        threshold = annotation_diameter_mm / 4
        if all(
            abs(candidate_center_xyz[i] - annotation_center_xyz[i]) <= threshold
            for i in range(3)
        ):
            return annotation_diameter_mm
    return 0.0


@functools.lru_cache(maxsize=4)
def _load_candidate_info_list(
    require_on_disk: bool,
    data_dir: str,
    candidates_filename: str,
) -> list[CandidateInfoTuple]:
    subset_map = _load_series_subset_map(data_dir)
    if not subset_map and require_on_disk:
        log.warning("No .mhd files found under %s", data_dir)
    present_on_disk_set = set(subset_map)
    diameter_dict = _load_annotations(data_dir)

    candidate_info_list: list[CandidateInfoTuple] = []
    candidates_path = os.path.join(data_dir, candidates_filename)
    with open(candidates_path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            series_uid = row[0]
            if require_on_disk and series_uid not in present_on_disk_set:
                continue
            candidate_center_xyz = (float(row[1]), float(row[2]), float(row[3]))
            candidate_diameter_mm = _match_annotation_diameter(
                candidate_center_xyz, diameter_dict.get(series_uid, ())
            )
            candidate_info_list.append(
                CandidateInfoTuple(
                    bool(int(row[4])),
                    candidate_diameter_mm,
                    series_uid,
                    candidate_center_xyz,
                )
            )

    candidate_info_list.sort(reverse=True)
    return candidate_info_list


def getCandidateInfoList(require_on_disk: bool = True) -> list[CandidateInfoTuple]:
    """Load and cache sorted LUNA16 candidate metadata from CSV annotations."""
    return _load_candidate_info_list(
        require_on_disk,
        get_luna_data_dir(),
        get_candidates_csv_filename(),
    )


def _clear_candidate_info_caches() -> None:
    """Clear candidate, annotation, and on-disk subset-map caches."""
    _load_candidate_info_list.cache_clear()
    _load_annotations.cache_clear()
    _load_series_subset_map.cache_clear()


getCandidateInfoList.cache_clear = _clear_candidate_info_caches


def assert_no_heldout_series(
    candidates: Sequence[CandidateInfoTuple],
    subset_map: Mapping[str, str],
    split_name: str,
) -> None:
    """Raise ``HeldOutLeakError`` if any candidate belongs to ``HELDOUT_TEST_SUBSETS``.

    Series UIDs absent from ``subset_map`` (for example synthetic unit-test fixtures
    not backed by on-disk ``subset*/*.mhd`` files) are treated as allowed.
    """
    heldout_set = set(HELDOUT_TEST_SUBSETS)
    leaked_series: set[str] = set()
    leaked_subsets: set[str] = set()
    leaked_candidates = 0

    for candidate in candidates:
        subset_name = subset_map.get(candidate.series_uid)
        if subset_name in heldout_set:
            leaked_series.add(candidate.series_uid)
            leaked_subsets.add(subset_name)
            leaked_candidates += 1

    if leaked_series:
        subsets_str = ", ".join(sorted(leaked_subsets))
        raise HeldOutLeakError(
            f"Held-out test set leak detected in {split_name}: "
            f"{len(leaked_series)} series ({leaked_candidates} candidates) from "
            f"[{subsets_str}] must never enter training or validation."
        )


def summarize_candidates(
    candidates: Sequence[CandidateInfoTuple],
    subset_map: Mapping[str, str],
) -> dict[str, Any]:
    """Return serializable series, candidate, class, and subset counts."""
    series_uids = {c.series_uid for c in candidates}
    pos_count = sum(1 for c in candidates if c.isNodule_bool)
    subsets = sorted(
        {subset_map[uid] for uid in series_uids if uid in subset_map}
    )
    return {
        "series_count": len(series_uids),
        "candidate_count": len(candidates),
        "positive_count": pos_count,
        "negative_count": len(candidates) - pos_count,
        "subsets": subsets,
    }


@functools.lru_cache(maxsize=1, typed=True)
def _get_ct_cached(series_uid: str, data_dir: str) -> Ct:
    return Ct(series_uid, data_dir=data_dir)


def getCt(series_uid: str) -> Ct:
    """Return a cached ``Ct`` volume for ``series_uid``."""
    return _get_ct_cached(series_uid, get_luna_data_dir())


getCt.cache_clear = _get_ct_cached.cache_clear


@functools.lru_cache(maxsize=4)
def _get_raw_cache(cache_dir: str, cache_scope: str):
    return getCache(cache_scope, cache_dir=cache_dir)


@functools.lru_cache(maxsize=4)
def _get_raw_candidate_fn(cache_dir: str, cache_scope: str):
    cache = _get_raw_cache(cache_dir, cache_scope)

    @cache.memoize(
        name=f"pulmonary_cad.data.datasets.getCtRawCandidate.{cache_scope}",
        typed=True,
    )
    def _fetch_raw_candidate(
        series_uid: str,
        center_xyz: tuple[float, ...],
        width_irc: tuple[int, ...],
    ) -> bytes:
        ct = getCt(series_uid)
        chunk, center_irc = ct.getRawCandidate(center_xyz, width_irc)
        return encode_hu_crop(chunk, center_irc)

    return _fetch_raw_candidate


def getCtRawCandidate(
    series_uid: str,
    center_xyz: Sequence[float],
    width_irc: Sequence[int],
) -> tuple[np.ndarray, IrcTuple]:
    """Fetch a 3D float32 candidate patch backed by the gzip-compressed int16 disk cache."""
    fn = _get_raw_candidate_fn(get_luna_cache_dir(), get_raw_cache_scope())
    return decode_hu_crop(fn(series_uid, tuple(center_xyz), tuple(width_irc)))


def _sort_candidates(candidates: list[CandidateInfoTuple], sortby_str: str) -> None:
    """Sort or shuffle ``candidates`` in-place according to ``sortby_str``."""
    if sortby_str == "label_and_size":
        return
    if sortby_str == "series_uid":
        candidates.sort(key=lambda x: (x.series_uid, x.center_xyz))
        return
    if sortby_str == "random":
        random.shuffle(candidates)
        return
    raise ValueError(
        f"Unknown sortby_str: {sortby_str!r}; expected 'label_and_size', "
        "'series_uid', or 'random'."
    )


def _split_by_series(
    candidates: list[CandidateInfoTuple],
    val_stride: int,
    is_val: bool,
) -> list[CandidateInfoTuple]:
    """Keep candidates on one side of a patient-level train/validation split.

    Unique ``series_uid`` values are sorted and every ``val_stride``-th series is
    assigned to validation, so no CT scan contributes crops to both splits.
    Input order is preserved.
    """
    series_uids = sorted({c.series_uid for c in candidates})
    val_series_set = set(series_uids[::val_stride])
    return [c for c in candidates if (c.series_uid in val_series_set) == is_val]


def _validate_balancing(
    ratio_int: int,
    epoch_size: int,
    pos_count: int,
    neg_count: int,
) -> None:
    """Raise ``ValueError`` for invalid balancing settings or an unusable class pool."""
    if ratio_int < 0:
        raise ValueError(f"ratio_int must be non-negative, got {ratio_int}")
    if not ratio_int:
        return
    if epoch_size <= 0:
        raise ValueError(f"epoch_size must be positive when balancing, got {epoch_size}")
    if min(pos_count, neg_count) == 0:
        raise ValueError(
            "Balanced sampling needs both classes, got "
            f"{pos_count} positive and {neg_count} negative candidates."
        )


def _select_heldout_test_candidates(
    candidates: list[CandidateInfoTuple],
    subset_map: Mapping[str, str],
) -> list[CandidateInfoTuple]:
    """Filter ``candidates`` to held-out test subsets, failing if none are staged."""
    heldout_set = set(HELDOUT_TEST_SUBSETS)
    selected = [
        c for c in candidates if subset_map.get(c.series_uid) in heldout_set
    ]
    if not selected:
        raise FileNotFoundError(
            f"No held-out test candidates found for {HELDOUT_TEST_SUBSETS}; "
            "stage subset9 for the final test evaluation."
        )
    return selected


def _validate_heldout_test_args(
    val_stride: int,
    is_val: bool | None,
    ratio_int: int,
    augmentation: AugmentationConfig | None,
) -> None:
    """Ensure held-out test datasets never enable splitting, balancing, or augmentation."""
    if val_stride != 0 or is_val:
        raise ValueError(
            "heldout_test=True cannot be combined with val_stride or isValSet_bool."
        )
    if ratio_int != 0 or augmentation is not None:
        raise ValueError(
            "heldout_test=True requires ratio_int=0 and augmentation=None."
        )


def _apply_split(
    candidates: list[CandidateInfoTuple],
    val_stride: int,
    is_val: bool | None,
) -> list[CandidateInfoTuple]:
    """Apply patient-level train/val splitting when ``val_stride > 0`` or ``is_val``."""
    if is_val:
        assert val_stride > 0, val_stride
        split_list = _split_by_series(candidates, val_stride, is_val=True)
        assert split_list
        return split_list
    if val_stride > 0:
        split_list = _split_by_series(candidates, val_stride, is_val=False)
        assert split_list
        return split_list
    return candidates


class LunaDataset(Dataset):
    """PyTorch ``Dataset`` yielding cropped 3D CT candidate tensors and labels.

    With ``ratio_int > 0`` the dataset is class-balanced: indices are grouped as
    one positive followed by ``ratio_int`` negatives, both pools wrap around, and
    ``len()`` is the fixed ``epoch_size``. Call :meth:`shuffleSamples` between
    epochs so each epoch draws fresh negatives. When ``augmentation`` is enabled,
    every returned crop is randomly transformed (use it for training only).
    """

    def __init__(
        self,
        val_stride: int = 0,
        isValSet_bool: bool | None = None,
        series_uid: str | None = None,
        sortby_str: str = "label_and_size",
        ratio_int: int = 0,
        epoch_size: int = 200_000,
        augmentation: AugmentationConfig | None = None,
        heldout_test: bool = False,
    ) -> None:
        self.candidateInfo_list = copy.copy(getCandidateInfoList())

        if series_uid:
            self.candidateInfo_list = [
                x for x in self.candidateInfo_list if x.series_uid == series_uid
            ]

        self.candidateInfo_list = self._enforce_heldout_policy(
            self.candidateInfo_list,
            heldout_test=heldout_test,
            val_stride=val_stride,
            is_val=isValSet_bool,
            ratio_int=ratio_int,
            augmentation=augmentation,
        )

        self.candidateInfo_list = _apply_split(
            self.candidateInfo_list, val_stride, isValSet_bool
        )
        _sort_candidates(self.candidateInfo_list, sortby_str)

        self.pos_list = [c for c in self.candidateInfo_list if c.isNodule_bool]
        self.neg_list = [c for c in self.candidateInfo_list if not c.isNodule_bool]
        _validate_balancing(ratio_int, epoch_size, len(self.pos_list), len(self.neg_list))
        self.ratio_int = ratio_int
        self.epoch_size = epoch_size
        self.augmentation = augmentation
        self.heldout_test = heldout_test

        split_label = (
            "held-out test"
            if heldout_test
            else ("validation" if isValSet_bool else "training")
        )
        log.info(
            "%r: %d %s samples from %d series (%d pos, %d neg, %s)",
            self,
            len(self.candidateInfo_list),
            split_label,
            len({c.series_uid for c in self.candidateInfo_list}),
            len(self.pos_list),
            len(self.neg_list),
            f"balanced 1:{ratio_int}" if ratio_int else "unbalanced",
        )

    @staticmethod
    def _enforce_heldout_policy(
        candidates: list[CandidateInfoTuple],
        *,
        heldout_test: bool,
        val_stride: int,
        is_val: bool | None,
        ratio_int: int,
        augmentation: AugmentationConfig | None,
    ) -> list[CandidateInfoTuple]:
        """Isolate held-out test subsets or reject any leak into non-test datasets."""
        subset_map = getSeriesSubsetMap()
        if heldout_test:
            _validate_heldout_test_args(val_stride, is_val, ratio_int, augmentation)
            return _select_heldout_test_candidates(candidates, subset_map)
        split_name = (
            "validation" if is_val else ("training" if val_stride > 0 else "dataset")
        )
        assert_no_heldout_series(candidates, subset_map, split_name)
        return candidates

    def shuffleSamples(self) -> None:
        """Reshuffle the positive and negative pools of a balanced dataset in place."""
        if self.ratio_int:
            random.shuffle(self.pos_list)
            random.shuffle(self.neg_list)

    def __len__(self) -> int:
        if self.ratio_int:
            return self.epoch_size
        return len(self.candidateInfo_list)

    def _candidate_at(self, ndx: int) -> CandidateInfoTuple:
        """Map ``ndx`` to a candidate, interleaving 1 positive per ``ratio_int`` negatives."""
        if not self.ratio_int:
            return self.candidateInfo_list[ndx]
        pos_ndx, offset = divmod(ndx, self.ratio_int + 1)
        if offset == 0:
            return self.pos_list[pos_ndx % len(self.pos_list)]
        neg_ndx = pos_ndx * self.ratio_int + offset - 1
        return self.neg_list[neg_ndx % len(self.neg_list)]

    def __getitem__(self, ndx: int):
        candidate_info_tup = self._candidate_at(ndx)
        width_irc = (32, 48, 48)

        candidate_a, center_irc = getCtRawCandidate(
            candidate_info_tup.series_uid,
            candidate_info_tup.center_xyz,
            width_irc,
        )

        candidate_a = np.ascontiguousarray(candidate_a, dtype=np.float32)
        candidate_t = torch.from_numpy(candidate_a).unsqueeze(0)
        if self.augmentation is not None:
            candidate_t = augment_candidate(candidate_t, self.augmentation)

        pos_t = torch.tensor(
            [
                not candidate_info_tup.isNodule_bool,
                candidate_info_tup.isNodule_bool,
            ],
            dtype=torch.long,
        )

        return (
            candidate_t,
            pos_t,
            candidate_info_tup.series_uid,
            torch.tensor(center_irc),
        )
