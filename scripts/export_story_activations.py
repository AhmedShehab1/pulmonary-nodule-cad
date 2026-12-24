#!/usr/bin/env python3
"""Export what the trained networks compute on the protagonist (`presentation/assets/story/`).

* ``classifier``: the strongest feature map of each of the four conv blocks, middle slice, for
  the locked Act II checkpoint. The score must equal the recorded test score.
* ``unet`` (with ``--unet``): input slice, one map per encoder and decoder level, and the
  probability map for the nodule's slice.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from export_story_volume import MANIFEST, REPO_ROOT, save_webp, window8

from pulmonary_cad.data.seg_datasets import CROP_SIZE, extractSegChunk
from pulmonary_cad.inference.classify_candidates import loadClassifier
from pulmonary_cad.models import NoduleUNet2D
from pulmonary_cad.utils.provenance import get_git_info, sha256_file, utc_now_iso, write_json_atomic

ACT2_RUNS = REPO_ROOT / "presentation" / "assets" / "act-2" / "runs"
UNET_DECK = 8  # channels per level shown in the film
CROP_NPY = REPO_ROOT / "presentation" / "assets" / "act-1" / "beat06_crop.npy"


def strongest_maps(maps_a: np.ndarray, count: int) -> list[int]:
    """Channels with the largest spread, strongest first."""
    return np.argsort(-maps_a.reshape(len(maps_a), -1).std(axis=1))[:count].tolist()


def to_uint8(map_a: np.ndarray) -> np.ndarray:
    """Scale one map to 0-255 between its own minimum and 99.5th percentile."""
    low, high = float(map_a.min()), float(np.percentile(map_a, 99.5))
    return window8(map_a, low, max(high, low + 1e-6))


def strip(maps: Sequence[np.ndarray], size: int) -> np.ndarray:
    """Nearest-neighbour maps to ``size`` x ``size`` and lay them side by side."""
    tiles = [np.kron(to_uint8(m), np.ones((size // m.shape[0],) * 2, dtype=np.uint8)) for m in maps]
    return np.hstack(tiles)


def classifier_features(model: torch.nn.Module, x: torch.Tensor) -> tuple[float, list[np.ndarray]]:
    """The score, and the activations ``(channels, index, row, col)`` after each conv block."""
    features = []
    with torch.inference_mode():
        score = float(model(x)[1][0, 1])
        feature = model.tail_batchnorm(x)
        for block in model.backbone:
            feature = block(feature)
            features.append(feature[0].numpy())
    return score, features


def save_volumes(path: Path, features: Sequence[np.ndarray], width: int = 256) -> None:
    """Every activation of every channel, block after block, as the pixels of one lossless image."""
    flat = np.concatenate([to_uint8(channel).ravel() for block in features for channel in block])
    padded = np.zeros(-(-len(flat) // width) * width, dtype=np.uint8)
    padded[: len(flat)] = flat
    path.parent.mkdir(exist_ok=True)
    Image.fromarray(padded.reshape(-1, width)).save(path, optimize=True)


def load_locked_classifier(checkpoint: Path) -> tuple[torch.nn.Module, float]:
    """The Act II classifier, only if it is the tested one, and its recorded score on the nodule."""
    report = json.loads(next(ACT2_RUNS.glob("*/eval_test.json")).read_text(encoding="utf-8"))
    if sha256_file(checkpoint) != report["checkpoint"]["sha256"]:
        raise ValueError("not the locked Act II checkpoint")
    return loadClassifier(checkpoint, torch.device("cpu")), report["protagonist"]["act1_nodule"]["max_score"]


def classifier_strips(features: Sequence[np.ndarray]) -> np.ndarray:
    """Six strong channels of each block, middle slice, one row per block."""
    middles = [block[:, block.shape[1] // 2] for block in features]
    return np.vstack([strip([middle[c] for c in strongest_maps(middle, 6)], 48) for middle in middles])


def export_classifier(out: Path, checkpoint: Path) -> dict[str, Any]:
    """Four conv blocks on the real crop, with the recorded score as a check."""
    model, recorded = load_locked_classifier(checkpoint)
    x = torch.from_numpy(np.load(CROP_NPY).astype(np.float32)).reshape(1, 1, 32, 48, 48)
    score, features = classifier_features(model, x)
    if abs(score - recorded) > 0.01:
        raise ValueError(f"score {score:.4f} differs from the recorded {recorded:.4f}")
    save_webp(out / "classifier_maps.webp", classifier_strips(features), 90)
    save_volumes(out / "film" / "classifier_volumes.png", features)
    return {
        "score_recomputed": score,
        "score_recorded": recorded,
        "block_shapes": [list(block.shape) for block in features],
        "tile": 48,
        "maps": 6,
        "params": sum(p.numel() for p in model.parameters()),
    }


def unet_levels(model: NoduleUNet2D, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Every encoder then decoder feature map, and the probability map."""
    levels: list[torch.Tensor] = []
    hooks = [m.register_forward_hook(lambda _m, _i, out: levels.append(out[0])) for m in (*model.down_blocks, *model.up_blocks)]
    with torch.inference_mode():
        _, probs = model(x)
    for hook in hooks:
        hook.remove()
    return levels, probs[0, 0]


def export_unet(out: Path, checkpoint: Path, data_dir: Path) -> dict[str, Any]:
    """U-Net maps for a 96 x 96 window around the protagonist nodule."""
    from pulmonary_cad.data.ct import Ct
    from pulmonary_cad.data.masks import AnnotationTuple, buildNoduleMask

    hero = json.loads(MANIFEST.read_text(encoding="utf-8"))["protagonist"]
    ct = Ct(hero["series_uid"], data_dir=str(data_dir))
    annotation = AnnotationTuple(tuple(hero["annotation_xyz_mm"]), hero["diameter_mm"])
    mask_a = buildNoduleMask(ct.hu_a.shape, [annotation], ct.origin_xyz, ct.vxSize_xyz, ct.direction_a)
    index, row, col = hero["center_irc"]
    image_a, window_mask = extractSegChunk(ct.hu_a, mask_a, index, (row, col), size=CROP_SIZE)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = NoduleUNet2D(base_channels=state["config"]["base_channels"])
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    levels, probs = unet_levels(model, torch.from_numpy(image_a).unsqueeze(0))
    maps = [level[strongest_maps(level.numpy(), 1)[0]].numpy() for level in levels]
    decks = [strip([level[c].numpy() for c in strongest_maps(level.numpy(), UNET_DECK)], CROP_SIZE) for level in levels]
    (out / "film").mkdir(exist_ok=True)
    save_webp(out / "film" / "unet_decks.webp", np.vstack(decks), 84)
    save_webp(out / "unet_maps.webp", strip(maps, CROP_SIZE), 90)
    inputs = np.hstack([window8(s, -1000, 400) for s in image_a])
    save_webp(out / "unet_input.webp", inputs, 90)
    answer = np.hstack([window_mask.astype(np.uint8) * 255, np.round(probs.numpy() * 255).astype(np.uint8)])
    save_webp(out / "unet_answer.webp", answer, 95)
    return {
        "epoch": int(state["epoch"]),
        "sha256": sha256_file(checkpoint),
        "level_shapes": [list(level.shape) for level in levels],
        "tile": CROP_SIZE,
        "deck": UNET_DECK,
        "max_probability": float(probs.max()),
        "params": sum(p.numel() for p in model.parameters()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Export the requested networks into ``activations.json``, keeping what is already there."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--classifier", type=Path)
    parser.add_argument("--unet", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "presentation" / "assets" / "story")
    args = parser.parse_args(argv)
    path = args.out / "activations.json"
    payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"schema_version": 1}
    if args.classifier:
        payload["classifier"] = export_classifier(args.out, args.classifier)
    if args.unet:
        payload["unet"] = export_unet(args.out, args.unet, args.data_dir)
    payload.update(created_utc=utc_now_iso(), git=get_git_info())
    write_json_atomic(path, payload)
    print(json.dumps({k: v for k, v in payload.items() if k in ("classifier", "unet")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
