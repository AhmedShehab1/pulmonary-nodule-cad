"""Pure builders for classifier training ``run_summary.json`` records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from pulmonary_cad.config import get_candidates_csv_filename
from pulmonary_cad.data.datasets import (
    HELDOUT_TEST_SUBSETS,
    getSeriesSubsetMap,
    get_raw_cache_scope,
    summarize_candidates,
)
from pulmonary_cad.training.config import TrainingConfig
from pulmonary_cad.training.metrics import EpochMetrics
from pulmonary_cad.utils.provenance import utc_now_iso


@dataclass(frozen=True)
class BestRunState:
    """Snapshot of the best validation epoch observed so far in a run."""

    epoch: int | None
    score: float
    val_record: dict[str, Any] | None


@dataclass(frozen=True)
class RunContext:
    """Static run identity, git provenance, config, and dataset split summaries."""

    run_name: str
    started_utc: str
    git_info: dict[str, Any]
    config: TrainingConfig
    train_data_summary: dict[str, Any] | None
    val_data_summary: dict[str, Any] | None


def _val_record(metrics: EpochMetrics, val_scan_count: int | None) -> dict[str, Any]:
    """Serialize validation metrics with accuracy restricted to ``accuracy_trap_context``."""
    tp = int(metrics.pos_correct)
    fn = int(metrics.pos_count - metrics.pos_correct)
    fp = int(metrics.neg_count - metrics.neg_correct)
    tn = int(metrics.neg_correct)
    fp_per_scan = (
        float(fp / val_scan_count)
        if val_scan_count is not None and val_scan_count > 0
        else None
    )
    return {
        "loss": float(metrics.loss_all),
        "recall": float(metrics.recall),
        "precision": float(metrics.precision),
        "f1": float(metrics.f1),
        "auc": float(metrics.auc),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "positives": int(metrics.pos_count),
        "negatives": int(metrics.neg_count),
        "fp_per_scan": fp_per_scan,
        "accuracy_trap_context": {
            "accuracy_pct": float(metrics.correct_all),
            "recall": float(metrics.recall),
        },
    }


def _train_record(metrics: EpochMetrics) -> dict[str, Any]:
    """Serialize training metrics with accuracy restricted to ``accuracy_trap_context``."""
    return {
        "loss": float(metrics.loss_all),
        "recall": float(metrics.recall),
        "precision": float(metrics.precision),
        "f1": float(metrics.f1),
        "accuracy_trap_context": {
            "accuracy_pct": float(metrics.correct_all),
            "recall": float(metrics.recall),
        },
    }


def epoch_record(
    epoch: int,
    seconds: float,
    split_metrics: dict[str, EpochMetrics],
    val_scan_count: int | None,
) -> dict[str, Any]:
    """Build one per-epoch dictionary entry for ``run_summary.json``."""
    return {
        "epoch": int(epoch),
        "seconds": round(float(seconds), 3),
        "train": _train_record(split_metrics["trn"]),
        "val": _val_record(split_metrics["val"], val_scan_count),
    }


def summarize_dataset_split(dataset: Any) -> dict[str, Any] | None:
    """Summarize ``dataset.candidateInfo_list`` when present (None for stub datasets)."""
    candidates = getattr(dataset, "candidateInfo_list", None)
    if candidates is None:
        return None
    return summarize_candidates(candidates, getSeriesSubsetMap())


def build_run_summary(
    context: RunContext,
    status: str,
    best: BestRunState,
    epochs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the complete schema-version-1 ``run_summary.json`` payload."""
    candidates_csv = get_candidates_csv_filename()
    best_payload: dict[str, Any] | None = None
    if best.epoch is not None and best.val_record is not None:
        best_payload = {
            "epoch": int(best.epoch),
            "score": float(best.score),
            "checkpoint": (
                "checkpoints/best.pt" if context.config.save_checkpoints else None
            ),
            "val": best.val_record,
        }

    return {
        "schema_version": 1,
        "kind": "classifier_training_run",
        "run_name": context.run_name,
        "experiment_group": context.config.experiment_group,
        "status": status,
        "started_utc": context.started_utc,
        "updated_utc": utc_now_iso(),
        "git": dict(context.git_info),
        "seed": context.config.seed,
        "config": context.config.to_dict(),
        "data": {
            "candidates_csv": candidates_csv,
            "cache_scope": get_raw_cache_scope(candidates_csv),
            "heldout_test_subsets": list(HELDOUT_TEST_SUBSETS),
            "train": context.train_data_summary,
            "val": context.val_data_summary,
        },
        "checkpoint_metric": context.config.checkpoint_metric,
        "best": best_payload,
        "epochs": list(epochs),
    }
