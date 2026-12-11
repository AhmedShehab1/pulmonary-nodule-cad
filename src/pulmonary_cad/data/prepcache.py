"""Candidate disk-cache warming utility and CLI entry point."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Sequence

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from pulmonary_cad.config import get_candidates_csv_filename
from pulmonary_cad.data.datasets import LunaDataset, get_raw_cache_scope
from pulmonary_cad.utils.logging import configure_logging

log = logging.getLogger(
    "pulmonary_cad.data.prepcache" if __name__ == "__main__" else __name__
)


def warm_candidate_cache(batch_size: int = 1024, num_workers: int = 4) -> int:
    """Populate the compressed disk cache in series order and return sample count."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be non-negative, got {num_workers}")

    candidates_csv = get_candidates_csv_filename()
    cache_scope = get_raw_cache_scope(candidates_csv)
    dataset = LunaDataset(sortby_str="series_uid")
    total_candidates = len(dataset)
    log.info(
        "Warming candidate cache for %d candidates (csv=%s, scope=%s, batch_size=%d, num_workers=%d)",
        total_candidates,
        candidates_csv,
        cache_scope,
        batch_size,
        num_workers,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )
    for _ in tqdm(loader, desc="Warming candidate cache"):
        pass

    log.info("Finished warming candidate cache (%d candidates)", total_candidates)
    return total_candidates


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for candidate disk-cache warming."""
    parser = argparse.ArgumentParser(
        description="Warm the LUNA16 3D candidate disk cache in series order.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Batch size used while iterating candidates.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Configure logging, parse CLI flags, and warm the candidate disk cache."""
    configure_logging()
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    return warm_candidate_cache(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


def cli(argv: Sequence[str] | None = None) -> int:
    """Console entry point returning an integer process exit code."""
    main(argv)
    return 0


if __name__ == "__main__":
    sys.exit(cli())
