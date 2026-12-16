"""Unit tests for the segmentation slice dataset (task S2). CPU only, no LUNA16 data."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

from pulmonary_cad import config
from pulmonary_cad.data import datasets
from pulmonary_cad.data import masks
from pulmonary_cad.data import seg_datasets as seg
from pulmonary_cad.data.datasets import HeldOutLeakError
from pulmonary_cad.data.seg_datasets import (
    CROP_SIZE,
    LunaSegmentationDataset,
    cropSample,
    extractSegChunk,
    getSegSeriesList,
    getWindowSliceIndices,
)

SERIES_UIDS = tuple(f"seg_uid_{i:03d}" for i in range(4))
SHAPE_IRC = (12, 160, 160)  # slices, rows, cols
NODULE_XYZ = (80.0, 70.0, 6.0)  # mm; spacing 1 mm and origin 0, so IRC (6, 70, 80)


@pytest.fixture
def synthetic_luna(tmp_path, monkeypatch):
    """Four tiny scans, one 10 mm nodule each, in a LUNA16-style folder."""
    data_dir, cache_dir = tmp_path / "data", tmp_path / "cache"
    subset_dir = data_dir / "subset0"
    subset_dir.mkdir(parents=True)

    hu_a = np.full(SHAPE_IRC, -800, dtype=np.int16)
    for i in range(SHAPE_IRC[0]):
        hu_a[i, 0, 0] = i  # slice number in the corner, to check the window's order
    image = sitk.GetImageFromArray(hu_a)
    image.SetOrigin((0.0, 0.0, 0.0))
    image.SetSpacing((1.0, 1.0, 1.0))

    annotation_rows = ["seriesuid,coordX,coordY,coordZ,diameter_mm"]
    candidate_rows = ["seriesuid,coordX,coordY,coordZ,class"]
    for uid in SERIES_UIDS:
        sitk.WriteImage(image, str(subset_dir / f"{uid}.mhd"))
        annotation_rows.append(f"{uid},{NODULE_XYZ[0]},{NODULE_XYZ[1]},{NODULE_XYZ[2]},10.0")
        candidate_rows.append(f"{uid},{NODULE_XYZ[0]},{NODULE_XYZ[1]},{NODULE_XYZ[2]},1")
        candidate_rows.append(f"{uid},20.0,20.0,3.0,0")
    (data_dir / "annotations.csv").write_text("\n".join(annotation_rows) + "\n")
    (data_dir / config.get_candidates_csv_filename()).write_text("\n".join(candidate_rows) + "\n")

    monkeypatch.setenv("LUNA_DATA_DIR", str(data_dir))
    monkeypatch.setenv("LUNA_CACHE_DIR", str(cache_dir))
    datasets.getCandidateInfoList.cache_clear()
    datasets.getCt.cache_clear()
    masks.getAnnotationsByUid.cache_clear()
    seg._get_seg_cached_fns.cache_clear()
    yield data_dir
    datasets.getCandidateInfoList.cache_clear()
    datasets.getCt.cache_clear()
    masks.getAnnotationsByUid.cache_clear()
    seg._get_seg_cached_fns.cache_clear()


def test_window_repeats_the_edge_slices():
    assert getWindowSliceIndices(1, 140) == [0, 0, 0, 1, 2, 3, 4]
    assert getWindowSliceIndices(70, 140) == [67, 68, 69, 70, 71, 72, 73]
    assert getWindowSliceIndices(139, 140) == [136, 137, 138, 139, 139, 139, 139]


@pytest.mark.parametrize(
    ("slice_ndx", "slice_count", "context_slices"),
    [(-1, 10, 3), (10, 10, 3), (0, 0, 3), (0, 10, -1)],
)
def test_window_rejects_bad_arguments(slice_ndx, slice_count, context_slices):
    with pytest.raises(ValueError):
        getWindowSliceIndices(slice_ndx, slice_count, context_slices)


def test_chunk_has_7_slices_and_the_middle_slice_mask():
    hu_a = np.zeros((20, 200, 200), dtype=np.float32)
    hu_a[:, 0, 0] = np.arange(20)
    mask_a = np.zeros_like(hu_a, dtype=bool)
    mask_a[10, 100, 100] = True
    mask_a[11, 100, 100] = True

    image_a, window_mask_a = extractSegChunk(hu_a, mask_a, 10, (100, 100), size=128)

    assert image_a.shape == (7, 128, 128) and image_a.dtype == np.float32
    assert window_mask_a.shape == (128, 128) and window_mask_a.dtype == bool
    assert int(window_mask_a.sum()) == 1  # only slice 10's mask, not slice 11's
    assert window_mask_a[64, 64]  # window starts at 100 - 64 = 36


def test_chunk_moves_inwards_at_the_scan_edge():
    hu_a = np.zeros((20, 200, 200), dtype=np.float32)
    hu_a[:, 0, 0] = np.arange(20)
    image_a, _ = extractSegChunk(hu_a, np.zeros_like(hu_a, dtype=bool), 1, (5, 5), size=128)

    assert image_a[:, 0, 0].tolist() == [0, 0, 0, 1, 2, 3, 4]  # window clamped to row 0, col 0


def test_chunk_rejects_bad_inputs():
    hu_a = np.zeros((20, 100, 100), dtype=np.float32)
    with pytest.raises(ValueError, match="same shape"):
        extractSegChunk(hu_a, np.zeros((20, 100, 99), dtype=bool), 5, (50, 50))
    with pytest.raises(ValueError, match="does not fit"):
        extractSegChunk(hu_a, np.zeros_like(hu_a, dtype=bool), 5, (50, 50), size=128)


def test_crop_size_and_bounds():
    image_a = np.zeros((7, 128, 128), dtype=np.float32)
    mask_a = np.zeros((128, 128), dtype=bool)

    crop_image_a, crop_mask_a = cropSample(image_a, mask_a, (32, 0))
    assert crop_image_a.shape == (7, CROP_SIZE, CROP_SIZE)
    assert crop_mask_a.shape == (CROP_SIZE, CROP_SIZE)
    with pytest.raises(ValueError, match="does not fit"):
        cropSample(image_a, mask_a, (33, 0))


def test_split_matches_the_classifier_and_never_shares_a_scan(synthetic_luna):
    train = getSegSeriesList(val_stride=2, isValSet_bool=False)
    val = getSegSeriesList(val_stride=2, isValSet_bool=True)

    assert set(train).isdisjoint(val)
    assert sorted(train + val) == sorted(SERIES_UIDS)
    classifier_val = {c.series_uid for c in datasets.LunaDataset(val_stride=2, isValSet_bool=True).candidateInfo_list}
    assert set(val) == classifier_val


def test_subset9_scan_is_rejected(synthetic_luna, monkeypatch):
    monkeypatch.setattr(seg, "getSeriesSubsetMap", lambda: {SERIES_UIDS[0]: "subset9"})

    with pytest.raises(HeldOutLeakError, match="subset9"):
        getSegSeriesList(val_stride=2, isValSet_bool=False)
    with pytest.raises(HeldOutLeakError, match="subset9"):
        LunaSegmentationDataset(val_stride=2, isValSet_bool=True)


def test_training_samples_have_the_right_shapes_and_mix(synthetic_luna):
    ds = LunaSegmentationDataset(val_stride=2, isValSet_bool=False, pos_every=3, neg_per_scan=4)

    assert len(ds.pos_list) == 2  # 2 training scans, 1 nodule each
    assert len(ds) == 6
    assert [s.has_nodule for s in ds.sample_list] == [True, False, False] * 2

    image_t, mask_t, series_uid, slice_ndx = ds[0]
    assert image_t.shape == (7, CROP_SIZE, CROP_SIZE) and image_t.dtype.is_floating_point
    assert mask_t.shape == (1, CROP_SIZE, CROP_SIZE)
    assert set(mask_t.unique().tolist()) <= {0.0, 1.0}
    assert mask_t.sum() > 0  # a nodule-centred crop always contains its nodule
    assert series_uid in SERIES_UIDS and slice_ndx == 6
    assert image_t[:, :, :].min() >= -1000 and image_t.max() <= 1000


def test_validation_set_is_fixed(synthetic_luna):
    ds = LunaSegmentationDataset(val_stride=2, isValSet_bool=True)
    first = [s for s in ds.sample_list]
    ds.shuffleSamples()

    assert ds.sample_list == first
    image_a, mask_a = ds[0][0], ds[0][1]
    assert np.array_equal(image_a.numpy(), ds[0][0].numpy())
    assert np.array_equal(mask_a.numpy(), ds[0][1].numpy())


def test_rejects_bad_sampling_settings(synthetic_luna):
    with pytest.raises(ValueError, match="pos_every"):
        LunaSegmentationDataset(pos_every=0)
    with pytest.raises(ValueError, match="val_stride"):
        LunaSegmentationDataset(val_stride=0, isValSet_bool=True)


def test_dataset_is_exported_from_the_data_package():
    import pulmonary_cad.data as data

    for name in ("LunaSegmentationDataset", "SegSampleTuple", "getCtSegChunk", "getWindowSliceIndices"):
        assert name in data.__all__
        assert getattr(data, name) is not None
