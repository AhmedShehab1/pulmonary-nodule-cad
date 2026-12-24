#!/usr/bin/env python3
"""Train the segmentation U-Net from the command line (the workflow of notebook 04)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Sequence

from pulmonary_cad.data.seg_datasets import LunaSegmentationDataset, getCtSegChunk
from pulmonary_cad.training.seg_config import SEG_CHECKPOINT_METRICS, SegTrainingConfig
from pulmonary_cad.training.segmentation import SegmentationTrainer
from pulmonary_cad.utils.logging import configure_logging

log = logging.getLogger("train_segmentation")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser; defaults match the recorded Act III runs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint-metric", choices=SEG_CHECKPOINT_METRICS, default="dice")
    parser.add_argument("--comment", default="subsets0-5")
    return parser


def warm_window_cache(datasets: Sequence[LunaSegmentationDataset]) -> int:
    """Cache every window scan by scan, so each CT is read from disk only once."""
    windows = sorted({sample for ds in datasets for sample in (*ds.pos_list, *ds.neg_pool)})
    for sample in windows:
        getCtSegChunk(sample.series_uid, sample.slice_ndx, sample.center_rc)
    return len(windows)


def main(argv: Sequence[str] | None = None) -> int:
    """Build the datasets, warm the cache, train, and print the run directory."""
    configure_logging()
    args = build_arg_parser().parse_args(argv)
    config = SegTrainingConfig(**vars(args))
    train_ds, val_ds = (
        LunaSegmentationDataset(
            val_stride=config.val_stride,
            isValSet_bool=is_val,
            pos_every=config.pos_every,
            neg_per_scan=config.neg_per_scan,
            seed=config.seed,
        )
        for is_val in (False, True)
    )
    start = time.perf_counter()
    count = warm_window_cache((train_ds, val_ds))
    log.info("Cached %d windows in %.0f s", count, time.perf_counter() - start)

    trainer = SegmentationTrainer(config, train_ds=train_ds, val_ds=val_ds)
    trainer.train()
    log.info("Best epoch %d", trainer.best_epoch)
    print(trainer.run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
