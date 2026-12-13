"""Diskcache storage wrapper with gzip compression for 3D CT candidate patches."""

from __future__ import annotations

import gzip
import os
import struct
from io import BytesIO
from typing import Sequence

import numpy as np
from diskcache import Disk, FanoutCache
from diskcache.core import MODE_BINARY

from pulmonary_cad.config import get_luna_cache_dir
from pulmonary_cad.data.coordinates import IrcTuple

_CROP_HEADER = struct.Struct("<6i")
_INT16_MIN = np.iinfo(np.int16).min
_INT16_MAX = np.iinfo(np.int16).max


def _validate_float_hu_range(chunk: np.ndarray) -> None:
    """Reject NaN/Inf or out-of-int16-range floating-point HU arrays."""
    if not np.isfinite(chunk).all():
        raise ValueError("HU crop contains non-finite values (NaN or Inf).")
    if float(chunk.min()) < _INT16_MIN or float(chunk.max()) > _INT16_MAX:
        raise ValueError(
            f"HU crop values outside int16 range [{_INT16_MIN}, {_INT16_MAX}]."
        )


def encode_hu_crop(
    chunk: np.ndarray,
    center_irc: IrcTuple | Sequence[int],
) -> bytes:
    """Losslessly pack a 3D integer-valued HU crop and ``center_irc`` into ``bytes``.

    Storing exact ``int16`` Hounsfield Units cuts uncompressed payload size in half
    relative to ``float32`` and produces a ``bytes`` object so ``GzipDisk`` applies
    gzip compression for payloads above ``min_file_size``.
    """
    if chunk.ndim != 3:
        raise ValueError(f"Expected a 3D crop array, got shape {chunk.shape!r}")
    if len(center_irc) != 3:
        raise ValueError(
            f"Expected 3-element center_irc, got {len(center_irc)} elements"
        )
    if np.issubdtype(chunk.dtype, np.floating):
        _validate_float_hu_range(chunk)

    chunk_i16 = np.ascontiguousarray(chunk, dtype="<i2")
    if not np.array_equal(chunk_i16, chunk):
        raise ValueError(
            "HU crop values must be exact int16 integers for lossless encoding."
        )

    header = _CROP_HEADER.pack(
        int(chunk_i16.shape[0]),
        int(chunk_i16.shape[1]),
        int(chunk_i16.shape[2]),
        int(center_irc[0]),
        int(center_irc[1]),
        int(center_irc[2]),
    )
    return header + chunk_i16.tobytes()


def decode_hu_crop(payload: bytes) -> tuple[np.ndarray, IrcTuple]:
    """Unpack ``encode_hu_crop`` bytes into a writable ``float32`` 3D array and ``IrcTuple``."""
    if len(payload) < _CROP_HEADER.size:
        raise ValueError(
            f"Corrupt HU crop payload: expected at least {_CROP_HEADER.size} bytes, "
            f"got {len(payload)}"
        )
    depth, height, width, ci, cr, cc = _CROP_HEADER.unpack_from(payload, 0)
    if min(depth, height, width) < 0:
        raise ValueError(
            f"Corrupt HU crop shape in header: {(depth, height, width)!r}"
        )
    expected_bytes = _CROP_HEADER.size + depth * height * width * 2
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Corrupt HU crop payload length: expected {expected_bytes} bytes, "
            f"got {len(payload)}"
        )

    chunk_f32 = (
        np.frombuffer(payload, dtype="<i2", offset=_CROP_HEADER.size)
        .reshape((depth, height, width))
        .astype(np.float32)
    )
    return chunk_f32, IrcTuple(ci, cr, cc)


class GzipDisk(Disk):
    """``diskcache.Disk`` subclass that transparently gzip-compresses binary payloads."""

    def store(self, value, read, key=None):
        """Compress binary buffers in 1 GiB chunks before storing on disk."""
        if type(value) is bytes and len(value) >= self.min_file_size:
            str_io = BytesIO()
            gz_file = gzip.GzipFile(mode="wb", compresslevel=1, fileobj=str_io)

            for offset in range(0, len(value), 2**30):
                gz_file.write(value[offset : offset + 2**30])
            gz_file.close()

            compressed_io = BytesIO(str_io.getvalue())
            # Pass compressed stream with read=True so Disk.store always uses MODE_BINARY,
            # even when compression shrinks the payload below self.min_file_size.
            return super().store(compressed_io, True)

        return super().store(value, read)

    def fetch(self, mode, filename, value, read):
        """Decompress binary payloads fetched from disk."""
        value = super().fetch(mode, filename, value, read)

        if mode == MODE_BINARY:
            str_io = BytesIO(value)
            gz_file = gzip.GzipFile(mode="rb", fileobj=str_io)
            read_csio = BytesIO()

            while True:
                uncompressed_data = gz_file.read(2**30)
                if uncompressed_data:
                    read_csio.write(uncompressed_data)
                else:
                    break

            value = read_csio.getvalue()

        return value


def getCache(scope_str: str, cache_dir: str | None = None) -> FanoutCache:
    """Create or open a sharded ``FanoutCache`` under the configured cache root."""
    base_dir = cache_dir if cache_dir is not None else get_luna_cache_dir()
    return FanoutCache(
        os.path.join(base_dir, scope_str),
        disk=GzipDisk,
        shards=64,
        timeout=1,
        size_limit=3e11,
    )
