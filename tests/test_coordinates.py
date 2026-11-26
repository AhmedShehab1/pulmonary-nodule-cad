"""Fast unit tests for package imports, coordinate transforms, caching, and crop bounds."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest
import SimpleITK as sitk

import pulmonary_cad
import pulmonary_cad.config as config
import pulmonary_cad.data as data
import pulmonary_cad.visualization as visualization
from pulmonary_cad.data.cache import getCache
from pulmonary_cad.data.coordinates import IrcTuple, XyzTuple, irc2xyz, xyz2irc
from pulmonary_cad.data.ct import Ct


def test_package_imports_are_clean_and_side_effect_free(tmp_path, monkeypatch):
    """Importing package modules should succeed cleanly without creating cache dirs."""
    monkeypatch.setenv("LUNA_CACHE_DIR", str(tmp_path / "unused_cache"))
    importlib.reload(config)
    importlib.reload(data)
    importlib.reload(visualization)
    importlib.reload(pulmonary_cad)

    assert pulmonary_cad.__version__ == "0.1.0"
    assert hasattr(data, "LunaDataset")
    assert hasattr(data, "Ct")
    assert hasattr(visualization, "showCandidate")
    assert hasattr(visualization, "findPositiveSamples")
    assert not (tmp_path / "unused_cache").exists()


def test_xyz_irc_roundtrip_identity():
    """Round-trip IRC -> XYZ -> IRC under standard anisotropic CT spacing."""
    origin_xyz = XyzTuple(-190.5, -185.2, -320.0)
    vx_size_xyz = XyzTuple(0.7, 0.7, 2.5)
    direction_a = np.eye(3, dtype=np.float64)

    for irc in [
        IrcTuple(0, 0, 0),
        IrcTuple(42, 210, 315),
        IrcTuple(130, 511, 511),
    ]:
        xyz = irc2xyz(irc, origin_xyz, vx_size_xyz, direction_a)
        recovered = xyz2irc(xyz, origin_xyz, vx_size_xyz, direction_a)
        assert isinstance(xyz, XyzTuple)
        assert isinstance(recovered, IrcTuple)
        assert recovered == irc


def test_xyz_irc_roundtrip_axis_flipped():
    """Round-trip IRC -> XYZ -> IRC when patient axes are flipped."""
    origin_xyz = XyzTuple(180.0, 200.0, -300.0)
    vx_size_xyz = XyzTuple(0.68, 0.68, 1.25)
    direction_a = np.diag([-1.0, -1.0, 1.0])

    irc = IrcTuple(75, 192, 344)
    xyz = irc2xyz(irc, origin_xyz, vx_size_xyz, direction_a)
    recovered = xyz2irc(xyz, origin_xyz, vx_size_xyz, direction_a)
    assert recovered == irc


def test_xyz_irc_roundtrip_rotated_direction():
    """Round-trip works with a non-symmetric 3D rotation matrix and sub-voxel jitter."""
    theta = math.radians(23.0)
    phi = math.radians(17.0)
    rz = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(phi), -math.sin(phi)],
            [0.0, math.sin(phi), math.cos(phi)],
        ]
    )
    direction_a = rz @ rx

    origin_xyz = XyzTuple(-150.0, -140.0, -280.0)
    vx_size_xyz = XyzTuple(0.75, 0.75, 2.0)

    irc = IrcTuple(55, 128, 256)
    xyz = irc2xyz(irc, origin_xyz, vx_size_xyz, direction_a)

    # Nudge within +/-0.25 voxel along each axis; nearest voxel index must match.
    offset_xyz = direction_a @ (np.array([0.2, -0.25, 0.15]) * np.array(vx_size_xyz))
    perturbed_xyz = XyzTuple(*(np.array(xyz) + offset_xyz))

    recovered = xyz2irc(perturbed_xyz, origin_xyz, vx_size_xyz, direction_a)
    assert recovered == irc


def test_matches_simpleitk_spatial_transform():
    """Verify coordinate conversions agree with SimpleITK physical/index transforms."""
    img = sitk.Image([32, 24, 16], sitk.sitkFloat32)
    img.SetOrigin((-100.0, -120.0, -200.0))
    img.SetSpacing((0.8, 0.9, 2.5))

    angle = math.radians(15.0)
    direction_flat = (
        math.cos(angle),
        -math.sin(angle),
        0.0,
        math.sin(angle),
        math.cos(angle),
        0.0,
        0.0,
        0.0,
        1.0,
    )
    img.SetDirection(direction_flat)

    origin_xyz = XyzTuple(*img.GetOrigin())
    vx_size_xyz = XyzTuple(*img.GetSpacing())
    direction_a = np.array(img.GetDirection()).reshape(3, 3)

    irc = IrcTuple(9, 14, 21)
    cri = (irc.col, irc.row, irc.index)

    sitk_xyz = img.TransformIndexToPhysicalPoint(cri)
    calc_xyz = irc2xyz(irc, origin_xyz, vx_size_xyz, direction_a)
    assert np.allclose(calc_xyz, sitk_xyz, atol=1e-6)

    sitk_cri = img.TransformPhysicalPointToIndex(sitk_xyz)
    calc_irc = xyz2irc(calc_xyz, origin_xyz, vx_size_xyz, direction_a)
    assert calc_irc == IrcTuple(sitk_cri[2], sitk_cri[1], sitk_cri[0])


def test_config_env_var_overrides(monkeypatch):
    """LUNA_DATA_DIR and LUNA_CACHE_DIR environment variables override defaults."""
    monkeypatch.setenv("LUNA_DATA_DIR", "/tmp/custom_luna_data")
    monkeypatch.setenv("LUNA_CACHE_DIR", "/tmp/custom_luna_cache")

    assert config.get_luna_data_dir() == "/tmp/custom_luna_data"
    assert config.get_luna_cache_dir() == "/tmp/custom_luna_cache"


def test_config_colab_defaults(monkeypatch):
    """Colab defaults resolve to /content/luna16 and /content/cache when /content exists."""
    monkeypatch.delenv("LUNA_DATA_DIR", raising=False)
    monkeypatch.delenv("LUNA_CACHE_DIR", raising=False)
    monkeypatch.setattr(config.os.path, "exists", lambda p: p == "/content")

    assert config.get_luna_data_dir() == "/content/luna16"
    assert config.get_luna_cache_dir() == "/content/cache"


def test_ct_missing_scan_raises_file_not_found(tmp_path):
    """Instantiating Ct for a non-existent UID raises an informative FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="missing_uid"):
        Ct("missing_uid", data_dir=str(tmp_path))


def test_ct_get_raw_candidate_bounds_clamping():
    """getRawCandidate clamps edge crops cleanly and preserves requested patch shape."""
    ct = Ct.__new__(Ct)
    ct.series_uid = "synthetic-ct"
    ct.hu_a = np.arange(64 * 96 * 96, dtype=np.float32).reshape(64, 96, 96)
    ct.origin_xyz = XyzTuple(0.0, 0.0, 0.0)
    ct.vxSize_xyz = XyzTuple(1.0, 1.0, 1.0)
    ct.direction_a = np.eye(3, dtype=np.float64)

    width_irc = (32, 48, 48)

    # Interior center
    chunk_mid, irc_mid = ct.getRawCandidate((48.0, 48.0, 32.0), width_irc)
    assert chunk_mid.shape == width_irc
    assert irc_mid == IrcTuple(32, 48, 48)

    # Near lower edge (clamps start index to 0)
    chunk_low, irc_low = ct.getRawCandidate((2.0, 3.0, 1.0), width_irc)
    assert chunk_low.shape == width_irc
    assert irc_low == IrcTuple(1, 3, 2)
    assert np.array_equal(chunk_low, ct.hu_a[0:32, 0:48, 0:48])

    # Near upper edge (clamps end index to axis length)
    chunk_high, irc_high = ct.getRawCandidate((94.0, 93.0, 62.0), width_irc)
    assert chunk_high.shape == width_irc
    assert irc_high == IrcTuple(62, 93, 94)
    assert np.array_equal(chunk_high, ct.hu_a[32:64, 48:96, 48:96])


def test_gzip_disk_cache_roundtrip(tmp_path):
    """GzipDisk FanoutCache accurately stores and retrieves bytes and candidate tuples."""
    cache = getCache("unit_test_scope", cache_dir=str(tmp_path))
    try:
        # Small bytes (< min_file_size) stored inline via MODE_RAW
        small_bytes = b"ct-voxel-payload-" * 64
        cache["small_bytes_key"] = small_bytes
        assert cache["small_bytes_key"] == small_bytes

        # Large bytes (>= min_file_size) compressed via GzipDisk and stored as MODE_BINARY
        large_bytes = b"ct-voxel-payload-" * 4096
        cache["large_bytes_key"] = large_bytes
        assert cache["large_bytes_key"] == large_bytes

        sample_arr = np.linspace(-1000.0, 1000.0, 32 * 48 * 48, dtype=np.float32).reshape(
            32, 48, 48
        )
        sample_irc = IrcTuple(10, 20, 30)
        cache["patch_key"] = (sample_arr, sample_irc)

        loaded_arr, loaded_irc = cache["patch_key"]
        assert loaded_irc == sample_irc
        assert np.array_equal(loaded_arr, sample_arr)
    finally:
        cache.close()
