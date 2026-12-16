"""CPU unit tests for the segmentation metrics. Made-up data, no LUNA16."""

from __future__ import annotations

import math

import pytest
import torch

from pulmonary_cad.training.seg_metrics import (
    SegCounts,
    compute_segmentation_metrics,
    countSegBatch,
    format_seg_metrics_line,
)


def _blank(batch: int = 1, size: int = 6) -> torch.Tensor:
    return torch.zeros(batch, 1, size, size)


def _toy_case() -> tuple[torch.Tensor, torch.Tensor]:
    """6x6 grid: true nodule 3x3 = 9 px, prediction 8 px of which 6 on the nodule."""
    mask = _blank()
    mask[..., 1:4, 1:4] = 1.0
    pred = _blank()
    pred[..., 1:3, 1:4] = 0.9  # 6 px on the nodule
    pred[..., 4, 0:2] = 0.9  # 2 px off the nodule
    return pred, mask


def test_hand_counted_toy_case():
    pred, mask = _toy_case()
    counts = countSegBatch(pred, mask)
    assert (counts.true_pos, counts.false_pos, counts.false_neg) == (6, 2, 3)

    m = compute_segmentation_metrics(counts, loss=0.3)
    assert m.dice == pytest.approx(12 / 17)  # 0.71
    assert m.recall == pytest.approx(6 / 9)  # 0.67
    assert m.precision == pytest.approx(6 / 8)  # 0.75
    assert m.hit_rate == 1.0


def test_predict_nothing_misses_the_nodule():
    _, mask = _toy_case()
    m = compute_segmentation_metrics(countSegBatch(_blank(), mask), loss=1.0)
    assert m.dice == 0.0
    assert m.recall == 0.0
    assert m.hit_rate == 0.0
    assert math.isnan(m.precision)  # nothing predicted


def test_empty_samples_count_false_alarms():
    probs = torch.cat([_blank(), _blank()])
    probs[0, 0, 0, 0] = 0.8  # one stray pixel on the first empty sample
    counts = countSegBatch(probs, _blank(batch=2))

    assert (counts.empty_samples, counts.empty_alarms) == (2, 1)
    assert counts.nodule_samples == 0
    m = compute_segmentation_metrics(counts, loss=0.5)
    assert m.false_alarm_rate == 0.5
    assert math.isnan(m.hit_rate)  # no nodule samples


def test_threshold_is_inclusive():
    mask = _blank()
    mask[..., 0, 0] = 1.0
    probs = _blank()
    probs[..., 0, 0] = 0.5
    assert countSegBatch(probs, mask, threshold=0.5).true_pos == 1
    assert countSegBatch(probs, mask, threshold=0.6).true_pos == 0


def test_counts_add_up_over_batches():
    pred, mask = _toy_case()
    one = countSegBatch(pred, mask)
    total = one + one
    assert total.true_pos == 12
    assert total.nodule_samples == 2
    assert SegCounts() + one == one


def test_scalar_dict_and_log_line():
    pred, mask = _toy_case()
    m = compute_segmentation_metrics(countSegBatch(pred, mask), loss=0.25)

    scalars = m.to_scalar_dict(omit_nan=True)
    assert scalars["seg/dice"] == pytest.approx(12 / 17)
    assert "seg/false_alarm_rate" not in scalars  # NaN: no empty samples

    line = format_seg_metrics_line("E1 val", m)
    assert line.startswith("E1 val 0.2500 loss")
    assert "hits 1/1" in line


@pytest.mark.parametrize(
    "probs, masks, threshold",
    [
        (_blank(), torch.zeros(1, 1, 6, 5), 0.5),  # shapes differ
        (torch.zeros(4), torch.zeros(4), 0.5),  # no batch axis
        (_blank(), _blank(), 1.5),  # threshold outside [0, 1]
    ],
)
def test_rejects_bad_inputs(probs, masks, threshold):
    with pytest.raises(ValueError):
        countSegBatch(probs, masks, threshold=threshold)
