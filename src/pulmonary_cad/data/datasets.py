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
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from pulmonary_cad.config import (
    get_candidates_csv_filename,
    get_luna_cache_dir,
    get_luna_data_dir,
)
from pulmonary_cad.data.augmentation import AugmentationConfig, augment_candidate
from pulmonary_cad.data.cache import getCache
from pulmonary_cad.data.coordinates import IrcTuple
from pulmonary_cad.data.ct import Ct

log = logging.getLogger(__name__)

RAW_CACHE_SCOPE = "luna_raw_candidates"

CandidateInfoTuple = namedtuple(
    "CandidateInfoTuple",
    "isNodule_bool, diameter_mm, series_uid, center_xyz",
)


def get_raw_cache_scope(candidates_filename: str | None = None) -> str:
    """Return a candidates-versioned diskcache scope directory name.

    Includes the configured candidates CSV stem (for example
    ``"luna_raw_candidates__candidates_V2"`` vs
    ``"luna_raw_candidates__candidates"``) so V1 and V2 disk caches — and any
    legacy unversioned ``"luna_raw_candidates"`` cache — remain strictly isolated.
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
def _load_candidate_info_list(
    require_on_disk: bool,
    data_dir: str,
    candidates_filename: str,
) -> list[CandidateInfoTuple]:
    mhd_files = glob.glob(os.path.join(data_dir, "subset*", "*.mhd"))
    if not mhd_files and require_on_disk:
        log.warning("No .mhd files found under %s", data_dir)
    present_on_disk_set = {os.path.splitext(os.path.basename(p))[0] for p in mhd_files}

    diameter_dict: dict[str, list[tuple[tuple[float, float, float], float]]] = defaultdict(list)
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

    candidate_info_list: list[CandidateInfoTuple] = []
    candidates_path = os.path.join(data_dir, candidates_filename)
    with open(candidates_path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            series_uid = row[0]
            if series_uid not in present_on_disk_set and require_on_disk:
                continue

            is_nodule_bool = bool(int(row[4]))
            candidate_center_xyz = (float(row[1]), float(row[2]), float(row[3]))

            candidate_diameter_mm = 0.0
            for annotation_center_xyz, annotation_diameter_mm in diameter_dict.get(
                series_uid, []
            ):
                for i in range(3):
                    delta_mm = abs(candidate_center_xyz[i] - annotation_center_xyz[i])
                    if delta_mm > annotation_diameter_mm / 4:
                        break
                else:
                    candidate_diameter_mm = annotation_diameter_mm
                    break

            candidate_info_list.append(
                CandidateInfoTuple(
                    is_nodule_bool,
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


getCandidateInfoList.cache_clear = _load_candidate_info_list.cache_clear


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
    ) -> tuple[np.ndarray, IrcTuple]:
        ct = getCt(series_uid)
        return ct.getRawCandidate(center_xyz, width_irc)

    return _fetch_raw_candidate


def getCtRawCandidate(
    series_uid: str,
    center_xyz: Sequence[float],
    width_irc: Sequence[int],
) -> tuple[np.ndarray, IrcTuple]:
    """Fetch a 3D candidate patch using the version-isolated gzip disk cache."""
    fn = _get_raw_candidate_fn(get_luna_cache_dir(), get_raw_cache_scope())
    return fn(series_uid, tuple(center_xyz), tuple(width_irc))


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
    if pos_count == 0 or neg_count == 0:
        raise ValueError(
            "Balanced sampling needs both classes, got "
            f"{pos_count} positive and {neg_count} negative candidates."
        )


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
    ) -> None:
        self.candidateInfo_list = copy.copy(getCandidateInfoList())

        if series_uid:
            self.candidateInfo_list = [
                x for x in self.candidateInfo_list if x.series_uid == series_uid
            ]

        if isValSet_bool:
            assert val_stride > 0, val_stride
            self.candidateInfo_list = _split_by_series(
                self.candidateInfo_list, val_stride, is_val=True
            )
            assert self.candidateInfo_list
        elif val_stride > 0:
            self.candidateInfo_list = _split_by_series(
                self.candidateInfo_list, val_stride, is_val=False
            )
            assert self.candidateInfo_list

        _sort_candidates(self.candidateInfo_list, sortby_str)

        self.pos_list = [c for c in self.candidateInfo_list if c.isNodule_bool]
        self.neg_list = [c for c in self.candidateInfo_list if not c.isNodule_bool]
        _validate_balancing(ratio_int, epoch_size, len(self.pos_list), len(self.neg_list))
        self.ratio_int = ratio_int
        self.epoch_size = epoch_size
        self.augmentation = augmentation

        log.info(
            "%r: %d %s samples from %d series (%d pos, %d neg, %s)",
            self,
            len(self.candidateInfo_list),
            "validation" if isValSet_bool else "training",
            len({c.series_uid for c in self.candidateInfo_list}),
            len(self.pos_list),
            len(self.neg_list),
            f"balanced 1:{ratio_int}" if ratio_int else "unbalanced",
        )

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
