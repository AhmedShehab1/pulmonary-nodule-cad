"""Environment-aware path configuration for LUNA16 CT data, caching, and run outputs."""

from __future__ import annotations

import os
from pathlib import Path


def get_luna_data_dir() -> str:
    """Resolve the root directory containing LUNA16 CSVs and subset folders.

    Checks the ``LUNA_DATA_DIR`` environment variable first. Otherwise uses
    Colab's local ``/content/luna16`` directory when ``/content`` exists, or
    falls back to the local data directory.
    """
    default_dir = (
        "/content/luna16"
        if os.path.exists("/content")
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


def get_runs_dir() -> Path:
    """Resolve the base directory used for training run logs and checkpoints.

    Checks the ``LUNA_RUNS_DIR`` environment variable first. Otherwise uses
    Google Drive at ``/content/drive/MyDrive/luna16_runs`` when mounted on
    Colab, or falls back to ``./runs`` locally.
    """
    env_dir = os.environ.get("LUNA_RUNS_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    if os.path.exists("/content/drive/MyDrive"):
        return Path("/content/drive/MyDrive/luna16_runs")
    return Path("./runs")


LUNA_DATA_DIR: str = get_luna_data_dir()
LUNA_CACHE_DIR: str = get_luna_cache_dir()
LUNA_RUNS_DIR: Path = get_runs_dir()
