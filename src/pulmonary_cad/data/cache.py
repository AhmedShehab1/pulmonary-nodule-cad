"""Diskcache storage wrapper with gzip compression for 3D CT candidate patches."""

from __future__ import annotations

import gzip
import os
from io import BytesIO

from diskcache import Disk, FanoutCache
from diskcache.core import MODE_BINARY

from pulmonary_cad.config import get_luna_cache_dir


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
