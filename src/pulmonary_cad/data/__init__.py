"""Data loading, coordinate transforms, caching, and dataset utilities for LUNA16."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pulmonary_cad.data.augmentation import (
    AugmentationConfig,
    augment_candidate,
    build_affine_transform,
)
from pulmonary_cad.data.cache import GzipDisk, getCache
from pulmonary_cad.data.coordinates import IrcTuple, XyzTuple, irc2xyz, xyz2irc
from pulmonary_cad.data.ct import Ct
from pulmonary_cad.data.datasets import (
    CandidateInfoTuple,
    LunaDataset,
    RAW_CACHE_SCOPE,
    getCandidateInfoList,
    getCt,
    getCtRawCandidate,
    get_raw_cache_scope,
)
from pulmonary_cad.data.masks import (
    AnnotationTuple,
    addSphere,
    buildNoduleMask,
    getAnnotationsByUid,
    getCtMask,
)
from pulmonary_cad.data.seg_datasets import (
    LunaSegmentationDataset,
    SegSampleTuple,
    SeriesSegInfo,
    cropSample,
    extractSegChunk,
    getCtSegChunk,
    getSegSeriesList,
    getSeriesSegInfo,
    getWindowSliceIndices,
)

if TYPE_CHECKING:
    from pulmonary_cad.data.prepcache import warm_candidate_cache

__all__ = [
    "AugmentationConfig",
    "augment_candidate",
    "build_affine_transform",
    "GzipDisk",
    "getCache",
    "IrcTuple",
    "XyzTuple",
    "irc2xyz",
    "xyz2irc",
    "Ct",
    "CandidateInfoTuple",
    "RAW_CACHE_SCOPE",
    "get_raw_cache_scope",
    "getCandidateInfoList",
    "getCt",
    "getCtRawCandidate",
    "LunaDataset",
    "AnnotationTuple",
    "addSphere",
    "buildNoduleMask",
    "getAnnotationsByUid",
    "getCtMask",
    "LunaSegmentationDataset",
    "SegSampleTuple",
    "SeriesSegInfo",
    "cropSample",
    "extractSegChunk",
    "getCtSegChunk",
    "getSegSeriesList",
    "getSeriesSegInfo",
    "getWindowSliceIndices",
    "warm_candidate_cache",
]


def __getattr__(name: str) -> Any:
    if name == "warm_candidate_cache":
        from pulmonary_cad.data.prepcache import warm_candidate_cache

        globals()["warm_candidate_cache"] = warm_candidate_cache
        return warm_candidate_cache
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")