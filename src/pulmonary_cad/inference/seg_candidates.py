"""Whole-scan nodule candidates from the segmentation U-Net (task S5).

1. ``predictScanProbs``: run the U-Net on every slice of a scan (7-slice window, full
   512 x 512) and stack the maps into one 3D probability volume, same shape as the scan.
2. ``groupCandidates``: keep voxels with ``prob >= threshold`` and group touching voxels
   into blobs (3D connected components). One blob is one candidate.
3. ``blobsToCandidates``: turn each blob centre (voxels, IRC) into mm (XYZ) with ``irc2xyz``.

``findScanCandidates`` does all three for one LUNA16 scan. ``writeCandidatesCsv`` saves the
hand-off file for the classifier: the columns of ``candidates.csv`` without ``class``,
plus the U-Net's highest probability and the blob size.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from pulmonary_cad.data.coordinates import irc2xyz
from pulmonary_cad.data.datasets import getCt
from pulmonary_cad.data.seg_datasets import CONTEXT_SLICES, getWindowSliceIndices
from pulmonary_cad.models.unet import DOWN_LEVELS
from pulmonary_cad.training.metrics import _validate_threshold

__all__ = [
    "CANDIDATE_CSV_HEADER",
    "BlobTuple",
    "SegCandidateTuple",
    "blobsToCandidates",
    "findScanCandidates",
    "groupCandidates",
    "predictScanProbs",
    "writeCandidatesCsv",
]

CANDIDATE_CSV_HEADER: tuple[str, ...] = ("seriesuid", "coordX", "coordY", "coordZ", "seg_prob", "voxels")


class BlobTuple(NamedTuple):
    """One group of touching voxels above the threshold, in voxel coordinates."""

    center_irc: tuple[float, float, float]  # probability-weighted centre (index, row, col)
    voxel_count: int
    max_prob: float


class SegCandidateTuple(NamedTuple):
    """One candidate for the classifier: a blob centre in mm and in voxels."""

    series_uid: str
    center_xyz: tuple[float, float, float]
    center_irc: tuple[float, float, float]
    voxel_count: int
    max_prob: float


def _validate_positive_int(value: int, name: str) -> None:
    """Raise ``ValueError`` if ``value`` is not a strictly positive integer."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if not isinstance(value, int):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_volume(volume_a: np.ndarray, name: str) -> None:
    """Raise ``ValueError`` unless ``volume_a`` is a 3D array (index, row, col)."""
    if volume_a.ndim != 3:
        raise ValueError(f"{name} must be 3D (index, row, col), got shape {volume_a.shape}")


def _validate_scan(hu_a: np.ndarray) -> None:
    """Raise ``ValueError`` unless ``hu_a`` is 3D with rows and cols divisible by 16."""
    _validate_volume(hu_a, "hu_a")
    divisor = 2**DOWN_LEVELS
    rows, cols = hu_a.shape[1:]
    if rows % divisor != 0:
        raise ValueError(f"scan rows must be divisible by {divisor}, got {rows}")
    if cols % divisor != 0:
        raise ValueError(f"scan cols must be divisible by {divisor}, got {cols}")


def _model_device(model: nn.Module) -> torch.device:
    """The device of the model's weights; CPU for a model without weights."""
    first = next(model.parameters(), None)
    if first is None:
        return torch.device("cpu")
    return first.device


def _windowBatch(hu_a: np.ndarray, start: int, stop: int, context_slices: int) -> torch.Tensor:
    """Stack the 7-slice windows of slices ``start .. stop - 1``: ``(stop - start, 7, rows, cols)``."""
    slice_count = hu_a.shape[0]
    windows = [hu_a[getWindowSliceIndices(i, slice_count, context_slices)] for i in range(start, stop)]
    return torch.from_numpy(np.stack(windows).astype(np.float32, copy=False))


@torch.no_grad()
def predictScanProbs(
    model: nn.Module,
    hu_a: np.ndarray,
    batch_size: int = 8,
    context_slices: int = CONTEXT_SLICES,
) -> np.ndarray:
    """Run the U-Net on every slice of a whole scan; returns float32 probabilities, same shape.

    Slice ``i`` of the result is the U-Net's map for the window around slice ``i``
    (edge slices repeated, as in training). The model is put in evaluation mode.
    """
    _validate_scan(hu_a)
    _validate_positive_int(batch_size, "batch_size")
    model.eval()
    device = _model_device(model)
    probs_a = np.zeros(hu_a.shape, dtype=np.float32)
    for start in range(0, hu_a.shape[0], batch_size):
        stop = min(start + batch_size, hu_a.shape[0])
        batch_t = _windowBatch(hu_a, start, stop, context_slices).to(device)
        _, probs_t = model(batch_t)
        probs_a[start:stop] = probs_t[:, 0].float().cpu().numpy()
    return probs_a


def groupCandidates(probs_a: np.ndarray, threshold: float = 0.5) -> list[BlobTuple]:
    """Group touching voxels with ``prob >= threshold`` into blobs, largest first.

    Touching means sharing a face (6 neighbours in 3D). Each blob's centre is weighted
    by the probabilities, so it leans towards where the U-Net is most sure.
    """
    _validate_volume(probs_a, "probs_a")
    _validate_threshold(threshold)
    labels_a, count = ndimage.label(probs_a >= threshold)
    if count == 0:
        return []

    index = np.arange(1, count + 1)
    centers = ndimage.center_of_mass(probs_a, labels_a, index)
    voxel_counts = np.bincount(labels_a.ravel(), minlength=count + 1)[1:]
    max_probs = ndimage.maximum(probs_a, labels_a, index)

    blobs = [
        BlobTuple(tuple(float(v) for v in center), int(size), float(max_prob))
        for center, size, max_prob in zip(centers, voxel_counts, max_probs)
    ]
    return sorted(blobs, key=lambda blob: blob.voxel_count, reverse=True)


def blobsToCandidates(
    series_uid: str,
    blobs: Sequence[BlobTuple],
    origin_xyz: Sequence[float],
    vxSize_xyz: Sequence[float],
    direction_a: np.ndarray,
) -> list[SegCandidateTuple]:
    """Add each blob's centre in mm (patient XYZ), using the scan's geometry."""
    candidates = []
    for blob in blobs:
        center_xyz = irc2xyz(blob.center_irc, origin_xyz, vxSize_xyz, direction_a)
        candidates.append(
            SegCandidateTuple(
                series_uid,
                (center_xyz.x, center_xyz.y, center_xyz.z),
                blob.center_irc,
                blob.voxel_count,
                blob.max_prob,
            )
        )
    return candidates


def findScanCandidates(
    model: nn.Module,
    series_uid: str,
    thresholds: Sequence[float] = (0.5,),
    batch_size: int = 8,
) -> dict[float, list[SegCandidateTuple]]:
    """Load a LUNA16 scan, run the U-Net once, and return its candidates for each threshold."""
    ct = getCt(series_uid)
    probs_a = predictScanProbs(model, ct.hu_a, batch_size)
    return {
        float(threshold): blobsToCandidates(
            series_uid,
            groupCandidates(probs_a, threshold),
            ct.origin_xyz,
            ct.vxSize_xyz,
            ct.direction_a,
        )
        for threshold in thresholds
    }


def writeCandidatesCsv(candidates: Sequence[SegCandidateTuple], path: str | Path) -> Path:
    """Write the hand-off file: ``seriesuid,coordX,coordY,coordZ,seg_prob,voxels``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(CANDIDATE_CSV_HEADER)
        for cand in candidates:
            x, y, z = cand.center_xyz
            writer.writerow(
                [cand.series_uid, f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", f"{cand.max_prob:.4f}", cand.voxel_count]
            )
    return path
