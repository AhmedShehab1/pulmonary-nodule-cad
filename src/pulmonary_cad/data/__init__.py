"""Data loading, coordinate transforms, caching, and dataset utilities for LUNA16."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pulmonary_cad.data.augmentation import (
    AugmentationConfig,
    augment_candidate,
    build_affine_transform,
)
from pulmonary_cad.data.cache import GzipDisk, decode_hu_crop, encode_hu_crop, getCache
from pulmonary_cad.data.coordinates import IrcTuple, XyzTuple, irc2xyz, xyz2irc
from pulmonary_cad.data.ct import Ct
from pulmonary_cad.data.datasets import (
    CandidateInfoTuple,
    HELDOUT_TEST_SUBSETS,
    HeldOutLeakError,
    LEGACY_FLOAT32_CACHE_SCOPES,
    LunaDataset,
    RAW_CACHE_SCOPE,
    assert_no_heldout_series,
    getAnnotations,
    getCandidateInfoList,
    getCt,
    getCtRawCandidate,
    getSeriesSubsetMap,
    get_raw_cache_scope,
    summarize_candidates,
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
    "decode_hu_crop",
    "encode_hu_crop",
    "getCache",
    "IrcTuple",
    "XyzTuple",
    "irc2xyz",
    "xyz2irc",
    "Ct",
    "CandidateInfoTuple",
    "HELDOUT_TEST_SUBSETS",
    "HeldOutLeakError",
    "LEGACY_FLOAT32_CACHE_SCOPES",
    "RAW_CACHE_SCOPE",
    "assert_no_heldout_series",
    "getAnnotations",
    "getSeriesSubsetMap",
    "get_raw_cache_scope",
    "getCandidateInfoList",
    "getCt",
    "getCtRawCandidate",
    "LunaDataset",
    "summarize_candidates",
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