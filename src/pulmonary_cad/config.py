"""Environment-aware path configuration for LUNA16 CT data and disk caching."""

from __future__ import annotations

import os


def get_luna_data_dir() -> str:
    """Resolve the root directory containing LUNA16 CSVs and subset folders.

    Checks the ``LUNA_DATA_DIR`` environment variable first. Otherwise uses the
    Google Drive mount path when running on Colab with Drive mounted, or falls
    back to the local data directory.
    """
    default_dir = (
        "/content/drive/MyDrive/<YOUR_LUNA_FOLDER>"
        if os.path.exists("/content/drive")
        else "data-unversioned/part2/luna"
    )
    return os.environ.get("LUNA_DATA_DIR", default_dir)


def get_luna_cache_dir() -> str:
    """Resolve the directory used for compressed candidate disk caches.

    Checks the ``LUNA_CACHE_DIR`` environment variable first. Otherwise uses
    Colab's local ``/content/cache`` SSD when available, or falls back to a
    local cache directory.
    """
    default_dir = (
        "/content/cache"
        if os.path.exists("/content")
        else "data-unversioned/cache"
    )
    return os.environ.get("LUNA_CACHE_DIR", default_dir)


LUNA_DATA_DIR: str = get_luna_data_dir()
LUNA_CACHE_DIR: str = get_luna_cache_dir()
