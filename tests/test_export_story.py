"""Story-deck exporters: tiling, windowing, crop bounds and nodule tiles, on synthetic data."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = str(Path(__file__).resolve().parent.parent / "scripts")


@pytest.fixture(scope="module")
def volume():
    sys.path.insert(0, SCRIPTS)
    yield importlib.import_module("export_story_volume")
    sys.path.remove(SCRIPTS)


@pytest.fixture(scope="module")
def nodules(volume):
    return importlib.import_module("export_story_nodules")


def test_window_maps_the_range_to_bytes(volume):
    np.testing.assert_array_equal(volume.window8(np.array([-2000, -1000, 400, 900]), -1000, 400), [0, 0, 255, 255])


def test_atlas_places_tiles_row_by_row(volume):
    stack = np.stack([np.full((2, 3), i, dtype=np.uint8) for i in range(5)])
    atlas = volume.tile_atlas(stack, columns=2)
    assert atlas.shape == (6, 6)
    assert [int(atlas[2 * (i // 2), 3 * (i % 2)]) for i in range(5)] == [0, 1, 2, 3, 4]


def test_crop_bounds_match_the_pipeline_crop_and_reject_edges(volume):
    assert volume.crop_bounds((142, 267, 378), (238, 512, 512)) == (slice(126, 158), slice(243, 291), slice(354, 402))
    with pytest.raises(ValueError, match="inside the scan"):
        volume.crop_bounds((5, 267, 378), (238, 512, 512))


def test_nodule_tile_is_centred_and_padded_with_air(nodules):
    hu_a = np.zeros((3, 60, 60), dtype=np.float32)
    hu_a[1, 2, 58] = 100
    tile = nodules.tile_around(hu_a, (1, 2, 58), size=8)
    assert tile.shape == (8, 8)
    assert tile[4, 4] == 100
    assert tile[0, 0] == -1000  # above the first row


def test_split_nodules_follows_scan_then_annotation_order(nodules, monkeypatch):
    monkeypatch.setattr(nodules, "getAnnotations", lambda: {"b": [((1, 2, 3), 5.0)], "a": [((0, 0, 0), 4.0), ((9, 9, 9), 6.0)]})
    rows = nodules.split_nodules(["a", "b", "c"])
    assert [(uid, ordinal, diameter) for uid, ordinal, _, diameter in rows] == [("a", 0, 4.0), ("a", 0, 6.0), ("b", 1, 5.0)]
