"""Reproducibility seeding, git provenance, file hashing, and atomic JSON I/O."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def get_git_info(start: Path | None = None) -> dict[str, Any]:
    """Return ``{"commit": str, "dirty": bool | None}`` for the repo without raising."""
    repo_dir = start if start is not None else Path(__file__).resolve().parents[3]
    try:
        commit_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = commit_proc.stdout.strip()
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        dirty = bool(status_proc.stdout.strip())
        if commit:
            return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        pass

    env_commit = os.environ.get("GIT_COMMIT", "").strip()
    return {"commit": env_commit or "unknown", "dirty": None}


def _sanitize_scalar(value: Any) -> Any:
    """Normalize leaf scalar values (floats, numpy scalars, paths) for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _sanitize_scalar(value.item())
    if isinstance(value, Path):
        return str(value)
    return value


def sanitize_for_json(value: Any) -> Any:
    """Recursively convert NaN/Inf floats to ``None`` and normalize paths/numpy scalars."""
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(item) for item in value]
    return _sanitize_scalar(value)


def write_json_atomic(path: Path | str, payload: Any) -> Path:
    """Atomically write strict JSON (no NaN/Inf tokens) to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    clean_payload = sanitize_for_json(payload)
    encoded = json.dumps(clean_payload, indent=2, allow_nan=False) + "\n"
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    try:
        tmp_path.write_text(encoded, encoding="utf-8")
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def sha256_file(path: Path | str) -> str:
    """Compute the lowercase hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    """Seed Python ``random``, NumPy, and PyTorch (CPU and CUDA) RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
