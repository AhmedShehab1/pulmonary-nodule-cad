"""Unit tests for the segmentation answer masks (task S1). No LUNA16 data needed."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pulmonary_cad.data.masks import (
    AnnotationTuple,
    addSphere,
    buildNoduleMask,
    getAnnotationsByUid,
    getCtMask,
)

# The study guide's example scan: origin (-200, -200, -400) mm, voxels 0.8 x 0.8 x 2.5 mm.
ORIGIN_XYZ = (-200.0, -200.0, -400.0)
VXSIZE_XYZ = (0.8, 0.8, 2.5)
DIRECTION_A = np.eye(3)
SHAPE_IRC = (140, 512, 512)
NODULE = AnnotationTuple(center_xyz=(40.0, 80.0, -225.0), diameter_mm=12.0)  # IRC (70, 350, 300)


def test_sphere_covers_center_and_stops_at_radius():
    mask_a = addSphere(np.zeros((40, 64, 64), dtype=bool), (20, 30, 30), 12.0, VXSIZE_XYZ)

    assert mask_a[20, 30, 30]
    assert mask_a[20, 30, 30 + 7]  # 7 voxels x 0.8 mm = 5.6 mm < 6 mm
    assert not mask_a[20, 30, 30 + 8]  # 6.4 mm > 6 mm
    assert mask_a[22, 30, 30]  # 2 slices x 2.5 mm = 5 mm
    assert not mask_a[23, 30, 30]  # 7.5 mm


def test_sphere_volume_matches_a_ball():
    mask_a = addSphere(np.zeros((40, 64, 64), dtype=bool), (20, 30, 30), 12.0, VXSIZE_XYZ)

    ball_mm3 = 4 / 3 * math.pi * 6.0**3
    mask_mm3 = mask_a.sum() * 0.8 * 0.8 * 2.5
    assert abs(mask_mm3 - ball_mm3) / ball_mm3 < 0.15


def test_sphere_at_the_scan_edge_is_clipped_not_an_error():
    mask_a = addSphere(np.zeros((10, 20, 20), dtype=bool), (0, 0, 0), 12.0, VXSIZE_XYZ)
    assert mask_a[0, 0, 0]
    assert mask_a.sum() > 0

    outside_a = addSphere(np.zeros((10, 20, 20), dtype=bool), (-50, 0, 0), 12.0, VXSIZE_XYZ)
    assert outside_a.sum() == 0


def test_example_nodule_lands_at_the_expected_voxels():
    mask_a = buildNoduleMask(SHAPE_IRC, [NODULE], ORIGIN_XYZ, VXSIZE_XYZ, DIRECTION_A)

    assert mask_a.shape == SHAPE_IRC
    assert mask_a.dtype == bool
    assert mask_a[70, 350, 300]
    per_slice = [int(mask_a[i].sum()) for i in range(67, 74)]
    assert per_slice == [0, 57, 145, 177, 145, 57, 0]
    assert int(mask_a.sum()) == 581


def test_no_annotations_gives_an_empty_mask():
    mask_a = buildNoduleMask((10, 20, 20), [], ORIGIN_XYZ, VXSIZE_XYZ, DIRECTION_A)
    assert mask_a.shape == (10, 20, 20)
    assert not mask_a.any()


def test_annotations_are_grouped_by_scan(tmp_path):
    (tmp_path / "annotations.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,diameter_mm\n"
        "1.2.3,40.0,80.0,-225.0,12.0\n"
        "1.2.3,-60.0,10.0,-300.0,5.0\n"
        "4.5.6,1.0,2.0,3.0,4.0\n"
    )
    by_uid = getAnnotationsByUid(str(tmp_path))

    assert len(by_uid["1.2.3"]) == 2
    assert by_uid["4.5.6"] == [AnnotationTuple((1.0, 2.0, 3.0), 4.0)]


def test_get_ct_mask_uses_the_scan_geometry(tmp_path):
    (tmp_path / "annotations.csv").write_text(
        "seriesuid,coordX,coordY,coordZ,diameter_mm\n1.2.3,40.0,80.0,-225.0,12.0\n"
    )
    fake_ct = SimpleNamespace(
        series_uid="1.2.3",
        hu_a=np.zeros(SHAPE_IRC, dtype=np.float32),
        origin_xyz=ORIGIN_XYZ,
        vxSize_xyz=VXSIZE_XYZ,
        direction_a=DIRECTION_A,
    )
    mask_a = getCtMask(fake_ct, data_dir=str(tmp_path))

    assert mask_a.shape == fake_ct.hu_a.shape
    assert int(mask_a.sum()) == 581


def test_annotations_follow_luna_data_dir_changes(tmp_path, monkeypatch):
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    for folder, uid in ((first_dir, "1.1.1"), (second_dir, "2.2.2")):
        folder.mkdir()
        (folder / "annotations.csv").write_text(
            f"seriesuid,coordX,coordY,coordZ,diameter_mm\n{uid},0.0,0.0,0.0,5.0\n"
        )
    getAnnotationsByUid.cache_clear()

    monkeypatch.setenv("LUNA_DATA_DIR", str(first_dir))
    assert list(getAnnotationsByUid()) == ["1.1.1"]
    monkeypatch.setenv("LUNA_DATA_DIR", str(second_dir))
    assert list(getAnnotationsByUid()) == ["2.2.2"]


@pytest.mark.parametrize("diameter_mm", [0.0, -3.0, float("nan"), float("inf")])
def test_sphere_rejects_bad_diameters(diameter_mm):
    with pytest.raises(ValueError, match="diameter_mm"):
        addSphere(np.zeros((10, 20, 20), dtype=bool), (5, 10, 10), diameter_mm, VXSIZE_XYZ)


def test_sphere_rejects_non_3d_inputs():
    with pytest.raises(ValueError, match="mask_a.shape"):
        addSphere(np.zeros((20, 20), dtype=bool), (5, 10, 10), 6.0, VXSIZE_XYZ)
    with pytest.raises(ValueError, match="center_irc"):
        addSphere(np.zeros((10, 20, 20), dtype=bool), (10, 10), 6.0, VXSIZE_XYZ)


def test_masks_are_exported_from_the_data_package():
    import pulmonary_cad.data as data

    for name in ("AnnotationTuple", "addSphere", "buildNoduleMask", "getAnnotationsByUid", "getCtMask"):
        assert name in data.__all__
        assert getattr(data, name) is not None