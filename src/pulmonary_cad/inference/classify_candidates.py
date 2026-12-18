"""Score segmentation candidates with the team's classifier (task S6).

For each candidate centre (mm) a 32 x 48 x 48 cube is cut from the scan, the same size the
classifier was trained on, and the classifier gives its nodule probability. Candidates at or
above the classifier's chosen threshold (from its ``eval_val.json``) are kept as nodules.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import torch

from pulmonary_cad.data.seg_datasets import _validate_positive_int
from pulmonary_cad.inference.seg_candidates import SegCandidateTuple, _model_device
from pulmonary_cad.models.classifier import NoduleClassifier3D
from pulmonary_cad.training.metrics import _validate_threshold

__all__ = [
    "CLASSIFIER_CROP_IRC",
    "keepNodules",
    "loadClassifier",
    "readCandidatesCsv",
    "scoreCandidates",
]

CLASSIFIER_CROP_IRC: tuple[int, int, int] = (32, 48, 48)


class CropSource(Protocol):
    """Anything that cuts a cube around a centre in mm, like a loaded ``Ct``."""

    def getRawCandidate(self, center_xyz: Sequence[float], width_irc: Sequence[int]) -> tuple[np.ndarray, object]: ...


def loadClassifier(checkpoint_path: str | Path, device: torch.device) -> NoduleClassifier3D:
    """Build the classifier from a training ``best.pt`` and put it in evaluation mode."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = NoduleClassifier3D(conv_channels=int(checkpoint["config"]["conv_channels"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _cropBatch(ct: CropSource, candidates: Sequence[SegCandidateTuple]) -> torch.Tensor:
    """Cut one cube per candidate: ``(len(candidates), 1, 32, 48, 48)`` in HU."""
    cubes = [ct.getRawCandidate(cand.center_xyz, CLASSIFIER_CROP_IRC)[0] for cand in candidates]
    return torch.from_numpy(np.stack(cubes).astype(np.float32, copy=False)).unsqueeze(1)


@torch.no_grad()
def scoreCandidates(
    classifier: torch.nn.Module,
    ct: CropSource,
    candidates: Sequence[SegCandidateTuple],
    batch_size: int = 64,
) -> np.ndarray:
    """The classifier's nodule probability for each candidate of one scan, in order."""
    _validate_positive_int(batch_size, "batch_size")
    classifier.eval()
    device = _model_device(classifier)
    scores = []
    for start in range(0, len(candidates), batch_size):
        batch_t = _cropBatch(ct, candidates[start : start + batch_size]).to(device)
        _, probs_t = classifier(batch_t)
        scores.append(probs_t[:, 1].float().cpu().numpy())
    if not scores:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(scores)


def keepNodules(
    candidates: Sequence[SegCandidateTuple],
    scores: np.ndarray,
    threshold: float,
) -> list[SegCandidateTuple]:
    """Keep the candidates whose classifier score is at or above ``threshold``."""
    _validate_threshold(threshold)
    if len(candidates) != len(scores):
        raise ValueError(f"{len(candidates)} candidates but {len(scores)} scores")
    return [cand for cand, score in zip(candidates, scores) if score >= threshold]


def readCandidatesCsv(path: str | Path) -> dict[str, list[SegCandidateTuple]]:
    """Read a file from ``writeCandidatesCsv`` back, grouped by scan.

    The file has no voxel centre, so ``center_irc`` is NaN; scoring only needs the mm centre.
    """
    candidates_by_uid: dict[str, list[SegCandidateTuple]] = {}
    with open(path, newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            cand = SegCandidateTuple(
                row["seriesuid"],
                (float(row["coordX"]), float(row["coordY"]), float(row["coordZ"])),
                (math.nan, math.nan, math.nan),
                int(row["voxels"]),
                float(row["seg_prob"]),
            )
            candidates_by_uid.setdefault(cand.series_uid, []).append(cand)
    return candidates_by_uid
