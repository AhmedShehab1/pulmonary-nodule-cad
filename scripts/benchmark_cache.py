#!/usr/bin/env python3
"""Benchmark cold vs warm candidate patch reads using the repo's real cache config.

Exercises ``pulmonary_cad.data.datasets.getCtRawCandidate`` backed by
``diskcache.FanoutCache`` with ``GzipDisk`` (64 shards) in an isolated cache
directory, prints a summary table, and writes structured JSON results.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

from pulmonary_cad.config import get_candidates_csv_filename, get_luna_data_dir
from pulmonary_cad.data.datasets import (
    CandidateInfoTuple,
    _get_ct_cached,
    _get_raw_cache,
    _get_raw_candidate_fn,
    getCandidateInfoList,
    getCt,
    getCtRawCandidate,
    get_raw_cache_scope,
)

DEFAULT_WIDTH_IRC = (32, 48, 48)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the cache benchmark."""
    parser = argparse.ArgumentParser(
        description="Benchmark cold vs warm candidate reads using FanoutCache + GzipDisk.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=200,
        help="Total number of candidates to benchmark across sampled scans.",
    )
    parser.add_argument(
        "--max-scans",
        type=int,
        default=10,
        help="Maximum distinct on-disk CT scans to sample candidates from.",
    )
    parser.add_argument(
        "--warm-repeats",
        type=int,
        default=3,
        help="Number of shuffled warm-cache passes (median reported).",
    )
    parser.add_argument(
        "--uncached-samples",
        type=int,
        default=40,
        help="Shuffled uncached reads (lru_cache(maxsize=1) only, no diskcache); 0 to skip.",
    )
    parser.add_argument(
        "--width-irc",
        type=int,
        nargs=3,
        default=list(DEFAULT_WIDTH_IRC),
        metavar=("D", "H", "W"),
        help="3D candidate crop dimensions (index, row, col).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Isolated directory for the benchmark FanoutCache (default: temp dir).",
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep the benchmark cache directory instead of deleting a temporary dir.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmark_cache_result.json"),
        help="Path to write the JSON benchmark report.",
    )
    return parser


def select_candidates(
    all_candidates: Sequence[CandidateInfoTuple],
    num_candidates: int,
    max_scans: int,
) -> tuple[list[CandidateInfoTuple], int]:
    """Select up to ``num_candidates`` round-robin across up to ``max_scans`` sorted scans."""
    if not all_candidates:
        raise RuntimeError(
            f"No on-disk candidates found under LUNA_DATA_DIR={get_luna_data_dir()!r}."
        )
    by_series: dict[str, list[CandidateInfoTuple]] = defaultdict(list)
    for item in all_candidates:
        by_series[item.series_uid].append(item)

    buckets = [
        sorted(by_series[uid], key=lambda item: item.center_xyz)
        for uid in sorted(by_series)[: max(1, max_scans)]
    ]
    round_robin = (
        item
        for row in itertools.zip_longest(*buckets)
        for item in row
        if item is not None
    )
    chosen = list(itertools.islice(round_robin, max(1, num_candidates)))
    chosen.sort(key=lambda item: (item.series_uid, item.center_xyz))
    distinct_scans = len({item.series_uid for item in chosen})
    return chosen, distinct_scans


def clear_memory_caches() -> None:
    """Clear in-process LRU caches so each benchmark phase starts cleanly."""
    getCt.cache_clear()
    _get_raw_cache.cache_clear()
    _get_raw_candidate_fn.cache_clear()


@contextmanager
def isolated_cache_dir(cache_dir: Path | None, keep_cache: bool) -> Iterator[Path]:
    """Point ``LUNA_CACHE_DIR`` to an isolated benchmark directory and restore afterward."""
    temp_ctx = None
    if cache_dir is not None:
        resolved = cache_dir.resolve()
        resolved.mkdir(parents=True, exist_ok=True)
    elif keep_cache:
        resolved = Path(tempfile.mkdtemp(prefix="pulmonary_cad_bench_"))
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="pulmonary_cad_bench_")
        resolved = Path(temp_ctx.name)

    prev_cache_env = os.environ.get("LUNA_CACHE_DIR")
    os.environ["LUNA_CACHE_DIR"] = str(resolved)
    cache_scope = get_raw_cache_scope()
    try:
        yield resolved
    finally:
        _get_raw_cache(str(resolved), cache_scope).close()
        clear_memory_caches()
        if prev_cache_env is None:
            os.environ.pop("LUNA_CACHE_DIR", None)
        else:
            os.environ["LUNA_CACHE_DIR"] = prev_cache_env
        if temp_ctx is not None:
            temp_ctx.cleanup()


def directory_size_bytes(root: Path) -> int:
    """Sum file sizes under ``root`` in bytes."""
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def git_commit_sha() -> str:
    """Return current HEAD commit SHA or 'unknown' if outside git."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _build_pass_metrics(
    count: int,
    elapsed_s: float,
    ct_before,
    ct_after,
) -> dict[str, float | int]:
    """Assemble timing and CT-cache stats for one pass."""
    return {
        "samples": count,
        "elapsed_s": elapsed_s,
        "ms_per_sample": (elapsed_s / count) * 1000.0,
        "samples_per_s": count / elapsed_s if elapsed_s > 0 else 0.0,
        "ct_cache_hits": ct_after.hits - ct_before.hits,
        "ct_cache_misses": ct_after.misses - ct_before.misses,
    }


def time_cached_pass(
    candidates: Sequence[CandidateInfoTuple],
    width_irc: tuple[int, int, int],
) -> dict[str, float | int]:
    """Run one pass through ``getCtRawCandidate`` and report timing + CT hits."""
    ct_before = _get_ct_cached.cache_info()
    start_s = time.perf_counter()
    for item in candidates:
        chunk, _ = getCtRawCandidate(item.series_uid, item.center_xyz, width_irc)
        _ = chunk.shape
    elapsed_s = time.perf_counter() - start_s
    return _build_pass_metrics(len(candidates), elapsed_s, ct_before, _get_ct_cached.cache_info())


def time_warm_passes(
    candidates: Sequence[CandidateInfoTuple],
    width_irc: tuple[int, int, int],
    repeats: int,
    seed: int,
) -> tuple[list[dict[str, float | int]], dict[str, float | int]]:
    """Run repeated shuffled warm-cache passes and return all runs plus the median."""
    warm_runs = []
    for rep in range(max(1, repeats)):
        getCt.cache_clear()
        shuffled = list(candidates)
        random.Random(seed + rep).shuffle(shuffled)
        warm_runs.append(time_cached_pass(shuffled, width_irc))

    median_ms = statistics.median(run["ms_per_sample"] for run in warm_runs)
    median_s = statistics.median(run["elapsed_s"] for run in warm_runs)
    median_summary = {
        "samples": len(candidates),
        "elapsed_s": median_s,
        "ms_per_sample": median_ms,
        "samples_per_s": len(candidates) / median_s if median_s > 0 else 0.0,
        "ct_cache_hits": sum(run["ct_cache_hits"] for run in warm_runs),
        "ct_cache_misses": sum(run["ct_cache_misses"] for run in warm_runs),
    }
    return warm_runs, median_summary


def time_uncached_shuffled_pass(
    candidates: Sequence[CandidateInfoTuple],
    width_irc: tuple[int, int, int],
    sample_limit: int,
    seed: int,
) -> dict[str, float | int] | None:
    """Time shuffled direct CT extraction using only ``getCt`` ``lru_cache(maxsize=1)``."""
    if sample_limit <= 0:
        return None
    shuffled = list(candidates)
    random.Random(seed).shuffle(shuffled)
    subset = shuffled[: min(sample_limit, len(shuffled))]
    getCt.cache_clear()
    ct_before = _get_ct_cached.cache_info()
    start_s = time.perf_counter()
    for item in subset:
        ct = getCt(item.series_uid)
        chunk, _ = ct.getRawCandidate(item.center_xyz, width_irc)
        _ = chunk.shape
    elapsed_s = time.perf_counter() - start_s
    return _build_pass_metrics(len(subset), elapsed_s, ct_before, _get_ct_cached.cache_info())


def format_summary_table(report: dict) -> str:
    """Format benchmark phases into a readable monospace table."""
    rows = [
        ("Cold (series-ordered -> gzip FanoutCache)", report["cold_series_ordered"]),
        ("Warm (shuffled <- gzip FanoutCache, median)", report["warm_shuffled_median"]),
    ]
    if report["uncached_shuffled"] is not None:
        rows.append(("Uncached (shuffled, lru_cache(maxsize=1) only)", report["uncached_shuffled"]))

    header = f"{'Phase':<48} {'N':>6} {'Time (s)':>10} {'ms/cand':>10} {'cand/s':>10} {'CT miss':>8}"
    divider = "-" * len(header)
    lines = [header, divider]
    for label, stats in rows:
        lines.append(
            f"{label:<48} {stats['samples']:>6d} {stats['elapsed_s']:>10.3f} "
            f"{stats['ms_per_sample']:>10.2f} {stats['samples_per_s']:>10.1f} "
            f"{stats['ct_cache_misses']:>8d}"
        )
    lines.append(divider)
    speedups = report["speedups"]
    lines.append(f"Cold-series / Warm-shuffled speedup     : {speedups['cold_series_vs_warm']:.2f}x")
    if speedups["uncached_shuffled_vs_warm"] is not None:
        lines.append(
            f"Uncached-shuffled / Warm-shuffled speedup: {speedups['uncached_shuffled_vs_warm']:.2f}x"
        )
    disk = report["cache_disk"]
    cfg = report["config"]
    lines.append(f"Candidates CSV / cache scope            : {cfg['candidates_csv']} / {cfg['cache_scope']}")
    lines.append(
        f"Gzip FanoutCache size (64 shards)       : {disk['total_mib']:.2f} MiB "
        f"({disk['kib_per_candidate']:.1f} KiB/candidate)"
    )
    return "\n".join(lines)


@dataclass(frozen=True)
class BenchmarkMeasurements:
    """Raw measurements collected across all cache benchmark phases."""

    width_irc: tuple[int, int, int]
    selected_count: int
    distinct_scans: int
    cache_bytes: int
    cold_stats: dict
    warm_runs: list[dict]
    warm_median: dict
    uncached_stats: dict | None


def _assemble_report(args: argparse.Namespace, data: BenchmarkMeasurements) -> dict:
    """Build the JSON-serializable benchmark report dictionary."""
    cold_vs_warm = data.cold_stats["ms_per_sample"] / data.warm_median["ms_per_sample"]
    uncached_vs_warm = (
        data.uncached_stats["ms_per_sample"] / data.warm_median["ms_per_sample"]
        if data.uncached_stats is not None
        else None
    )
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit_sha(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "luna_data_dir": get_luna_data_dir(),
        },
        "config": {
            "candidates_csv": get_candidates_csv_filename(),
            "cache_scope": get_raw_cache_scope(),
            "cache_backend": "diskcache.FanoutCache(disk=GzipDisk, shards=64, size_limit=3e11)",
            "ct_ram_cache": "_get_ct_cached @functools.lru_cache(maxsize=1, typed=True)",
            "num_candidates": data.selected_count,
            "distinct_scans": data.distinct_scans,
            "width_irc": list(data.width_irc),
            "warm_repeats": max(1, args.warm_repeats),
            "uncached_samples": args.uncached_samples,
            "seed": args.seed,
        },
        "cache_disk": {
            "total_bytes": data.cache_bytes,
            "total_mib": data.cache_bytes / (1024**2),
            "kib_per_candidate": (data.cache_bytes / data.selected_count) / 1024.0,
        },
        "cold_series_ordered": data.cold_stats,
        "warm_shuffled_runs": data.warm_runs,
        "warm_shuffled_median": data.warm_median,
        "uncached_shuffled": data.uncached_stats,
        "speedups": {
            "cold_series_vs_warm": cold_vs_warm,
            "uncached_shuffled_vs_warm": uncached_vs_warm,
        },
    }


def run_benchmark(args: argparse.Namespace) -> dict:
    """Execute cold, warm, and optional uncached passes in an isolated cache directory."""
    width_irc = (int(args.width_irc[0]), int(args.width_irc[1]), int(args.width_irc[2]))
    getCandidateInfoList.cache_clear()
    selected, distinct_scans = select_candidates(
        getCandidateInfoList(require_on_disk=True),
        num_candidates=args.num_candidates,
        max_scans=args.max_scans,
    )

    with isolated_cache_dir(args.cache_dir, args.keep_cache) as bench_cache_dir:
        clear_memory_caches()
        cold_stats = time_cached_pass(selected, width_irc)
        cache_bytes = directory_size_bytes(bench_cache_dir)
        warm_runs, warm_median = time_warm_passes(
            selected,
            width_irc=width_irc,
            repeats=args.warm_repeats,
            seed=args.seed,
        )
        uncached_stats = time_uncached_shuffled_pass(
            selected,
            width_irc=width_irc,
            sample_limit=args.uncached_samples,
            seed=args.seed + 1000,
        )

    measurements = BenchmarkMeasurements(
        width_irc=width_irc,
        selected_count=len(selected),
        distinct_scans=distinct_scans,
        cache_bytes=cache_bytes,
        cold_stats=cold_stats,
        warm_runs=warm_runs,
        warm_median=warm_median,
        uncached_stats=uncached_stats,
    )
    return _assemble_report(args, measurements)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI args, run cache benchmark, print table, and save JSON."""
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    report = run_benchmark(args)
    print(format_summary_table(report))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote JSON report to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
