"""CPU unit tests for whole-scan segmentation candidates (S5). Made-up data, no LUNA16."""

from __future__ import annotations

import csv
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
import pytest
import torch
from torch import nn

import pulmonary_cad.inference.seg_candidates as seg_candidates
from pulmonary_cad.data.masks import AnnotationTuple, buildNoduleMask
from pulmonary_cad.inference import (
    CANDIDATE_CSV_HEADER,
    BlobTuple,
    SegCandidateTuple,
    blobsToCandidates,
    findScanCandidates,
    groupCandidates,
    predictScanProbs,
    writeCandidatesCsv,
)
from pulmonary_cad.models import NoduleUNet2D

ORIGIN_XYZ = (-200.0, -200.0, -400.0)
VXSIZE_XYZ = (0.8, 0.8, 2.5)
DIRECTION_A = np.eye(3)
GEOMETRY = SimpleNamespace(origin_xyz=ORIGIN_XYZ, vxSize_xyz=VXSIZE_XYZ, direction_a=DIRECTION_A)


class MiddleSliceModel(nn.Module):
    """Stand-in for the U-Net: probability 1 where the middle slice is above 0 HU."""

    def forward(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = (batch[:, 3:4] > 0).float()
        return probs, probs


def _tiny_unet() -> NoduleUNet2D:
    torch.manual_seed(0)
    return NoduleUNet2D(base_channels=2)


def _two_blob_volume() -> np.ndarray:
    """A strong 2x2x2 blob and a weak 1x1x1 blob, far apart."""
    probs_a = np.zeros((6, 16, 16), dtype=np.float32)
    probs_a[1:3, 2:4, 2:4] = 0.9
    probs_a[4, 12, 12] = 0.6
    return probs_a


def test_predict_returns_one_probability_map_per_slice():
    hu_a = np.random.default_rng(0).uniform(-1000, 1000, (5, 32, 32)).astype(np.float32)
    probs_a = predictScanProbs(_tiny_unet(), hu_a, batch_size=2)  # last batch has 1 slice

    assert probs_a.shape == hu_a.shape
    assert probs_a.dtype == np.float32
    assert probs_a.min() >= 0.0
    assert probs_a.max() <= 1.0


def test_predict_uses_the_seven_slice_window_with_repeated_edges():
    model = _tiny_unet()
    hu_a = np.random.default_rng(1).uniform(-1000, 1000, (5, 32, 32)).astype(np.float32)
    probs_a = predictScanProbs(model, hu_a, batch_size=3)

    window_t = torch.from_numpy(hu_a[[0, 0, 0, 0, 1, 2, 3]]).unsqueeze(0)  # slice 0
    with torch.no_grad():
        _, expected = model(window_t)
    np.testing.assert_allclose(probs_a[0], expected[0, 0].numpy(), atol=1e-6)


@pytest.mark.parametrize("shape", [(5, 30, 32), (5, 32, 40), (32, 32)])
def test_predict_rejects_bad_scan_shapes(shape):
    with pytest.raises(ValueError):
        predictScanProbs(_tiny_unet(), np.zeros(shape, dtype=np.float32))


def test_group_finds_two_blobs_with_centres_and_sizes():
    blobs = groupCandidates(_two_blob_volume(), threshold=0.5)

    assert len(blobs) == 2
    big, small = blobs  # largest first
    assert big.voxel_count == 8
    assert big.center_irc == pytest.approx((1.5, 2.5, 2.5))
    assert big.max_prob == pytest.approx(0.9)
    assert small == BlobTuple((4.0, 12.0, 12.0), 1, pytest.approx(0.6))


def test_higher_threshold_drops_the_weak_blob():
    blobs = groupCandidates(_two_blob_volume(), threshold=0.7)
    assert [b.voxel_count for b in blobs] == [8]


def test_empty_volume_gives_no_candidates():
    assert groupCandidates(np.zeros((4, 16, 16), dtype=np.float32)) == []


@pytest.mark.parametrize("threshold", [-0.1, 1.5, float("nan")])
def test_group_rejects_bad_thresholds(threshold):
    with pytest.raises(ValueError):
        groupCandidates(_two_blob_volume(), threshold=threshold)


def test_true_mask_gives_back_the_annotated_centre_in_mm():
    """S5 "done when": a perfect U-Net output returns the annotated centre."""
    center_xyz = (-176.0, -176.0, -350.0)  # IRC (20, 30, 30) with this geometry
    mask_a = buildNoduleMask(
        (40, 64, 64), [AnnotationTuple(center_xyz, 6.0)], ORIGIN_XYZ, VXSIZE_XYZ, DIRECTION_A
    )
    blobs = groupCandidates(mask_a.astype(np.float32))
    candidates = blobsToCandidates("uid", blobs, GEOMETRY)

    assert len(candidates) == 1
    assert candidates[0].center_irc == pytest.approx((20.0, 30.0, 30.0))
    assert candidates[0].center_xyz == pytest.approx(center_xyz)
    assert candidates[0].voxel_count == int(mask_a.sum())


def test_find_scan_candidates_returns_one_list_per_threshold(monkeypatch):
    hu_a = np.full((6, 16, 16), -1000.0, dtype=np.float32)
    hu_a[2:4, 4:8, 4:8] = 100.0  # one dense spot on slices 2 and 3
    fake_ct = SimpleNamespace(
        hu_a=hu_a, origin_xyz=ORIGIN_XYZ, vxSize_xyz=VXSIZE_XYZ, direction_a=DIRECTION_A
    )
    monkeypatch.setattr(seg_candidates, "getCt", lambda series_uid: fake_ct)

    found = findScanCandidates(MiddleSliceModel(), "uid", thresholds=(0.5, 0.9))

    assert set(found) == {0.5, 0.9}
    (cand,) = found[0.5]
    assert cand.series_uid == "uid"
    assert cand.voxel_count == 32
    assert cand.center_irc == pytest.approx((2.5, 5.5, 5.5))


def test_write_candidates_csv(tmp_path):
    cand = SegCandidateTuple("uid", (1.0, 2.0, -3.5), (1.0, 2.0, 3.0), 12, 0.875)
    path = writeCandidatesCsv([cand], tmp_path / "out" / "candidates.csv")

    with open(path, newline="") as csv_file:
        rows = list(csv.reader(csv_file))
    assert tuple(rows[0]) == CANDIDATE_CSV_HEADER
    assert rows[1] == ["uid", "1.000", "2.000", "-3.500", "0.8750", "12"]


def test_group_candidates_matches_scipy_on_random_volumes():
    probs_a = np.random.default_rng(0).random((12, 32, 32)).astype(np.float32) ** 4
    blobs = groupCandidates(probs_a, 0.5)
    labels_a, count = ndimage.label(probs_a >= 0.5)
    index = np.arange(1, count + 1)
    expected = sorted(
        zip(
            ndimage.center_of_mass(probs_a.astype(np.float64), labels_a, index),
            np.bincount(labels_a.ravel())[1:],
            ndimage.maximum(probs_a, labels_a, index),
        ),
        key=lambda blob: blob[1],
        reverse=True,
    )
    assert len(blobs) == count
    for blob, (center, size, max_prob) in zip(blobs, expected):
        np.testing.assert_allclose(blob.center_irc, center, rtol=1e-9)
        assert blob.voxel_count == size
        assert blob.max_prob == float(max_prob)
