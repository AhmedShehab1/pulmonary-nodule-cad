"""Run trained models on whole CT scans: segmentation candidates, then the classifier on them."""

from __future__ import annotations

from pulmonary_cad.inference.classify_candidates import (
    CLASSIFIER_CROP_IRC,
    FLIP_DIMS,
    keepNodules,
    loadClassifier,
    readCandidatesCsv,
    scoreCandidates,
    scoreCandidatesAllViews,
)
from pulmonary_cad.inference.froc import FROC_FP_RATES, FrocResult, computeFroc, formatFroc
from pulmonary_cad.inference.seg_candidates import (
    CANDIDATE_CSV_HEADER,
    BlobTuple,
    SegCandidateTuple,
    blobsToCandidates,
    findScanCandidates,
    groupCandidates,
    predictScanProbs,
    writeCandidatesCsv,
)
from pulmonary_cad.inference.seg_evaluation import (
    DetectionCounts,
    evaluateCandidates,
    formatDetectionLine,
    matchScanCandidates,
)

__all__ = [
    "CANDIDATE_CSV_HEADER",
    "CLASSIFIER_CROP_IRC",
    "FLIP_DIMS",
    "FROC_FP_RATES",
    "BlobTuple",
    "DetectionCounts",
    "FrocResult",
    "SegCandidateTuple",
    "blobsToCandidates",
    "computeFroc",
    "evaluateCandidates",
    "findScanCandidates",
    "formatDetectionLine",
    "formatFroc",
    "groupCandidates",
    "keepNodules",
    "loadClassifier",
    "matchScanCandidates",
    "predictScanProbs",
    "readCandidatesCsv",
    "scoreCandidates",
    "scoreCandidatesAllViews",
    "writeCandidatesCsv",
]
