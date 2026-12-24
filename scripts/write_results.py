#!/usr/bin/env python3
"""Fill the segmentation results of ``README.md`` and ``presentation/STORY.md`` from the recorded reports.

Everything between ``<!-- results:<name> -->`` and ``<!-- /results:<name> -->`` is replaced, so
no result is ever typed by hand. Run it again whenever a report in
``presentation/assets/story/`` changes; ``--check`` only verifies that the files are current.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
STORY = ROOT / "presentation" / "assets" / "story"
ACT2 = ROOT / "presentation" / "assets" / "act-2" / "runs" / "2026-12-12_20.15.07_balanced_aug_nonoise_e30_s1"
SCOUTS = {
    "seed0": "Seed 0",
    "seed1": "Seed 1",
    "december": "December run",
    "mean": "Seeds 0 and 1, `mean`",
    "max": "Seeds 0 and 1, `max`",
    "mean3": "All three, `mean`",
}
VARIANTS = {
    "best_classifier": "Best classifier",
    "best_classifier_flips": "Best classifier + flips",
    "top3_classifiers": "Top 3 classifiers",
    "top3_classifiers_flips": "Top 3 classifiers + flips",
}
Report = Mapping[str, Any]


def load(path: Path) -> dict[str, Any]:
    """Read one recorded report."""
    return json.loads(path.read_text(encoding="utf-8"))


def share(nodules: Report) -> str:
    """For example ``93 / 105 (88.6%)``."""
    return f"{nodules['found']} / {nodules['total']} ({100 * nodules['found'] / nodules['total']:.1f}%)"


def interval(nodules: Report) -> str:
    """95% Wilson interval of a share, for example ``89% to 98%``."""
    low, high = binomtest(nodules["found"], nodules["total"]).proportion_ci(0.95, "wilson")
    return f"{100 * low:.0f}% to {100 * high:.0f}%"


def cpm(report: Report) -> float:
    """Average sensitivity at the seven LUNA16 false-alarm levels, for the selected scoring."""
    return report["variants"][report["selected_variant"]]["froc"]["cpm"]


def networks(report: Report) -> list[Report]:
    """The U-Nets behind a report, one or several."""
    unet = report["checkpoints"]["unet"]
    return unet.get("members", [unet])


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """A Markdown table."""
    return "\n".join("| " + " | ".join(cells) + " |" for cells in [head, ["---"] * len(head), *rows])


def froc_table(report: Report, names: Sequence[str]) -> str:
    """Share of nodules found at the seven LUNA16 false-alarm levels, one row per scoring variant."""

    def row(name: str) -> list[str]:
        froc = report["variants"][name]["froc"]
        mark = " (selected)" if name == report["selected_variant"] else ""
        return [VARIANTS[name] + mark, *(f"{p['sensitivity']:.3f}" for p in froc["points"]), f"{froc['cpm']:.3f}"]

    head = ["False alarms per scan", "1/8", "1/4", "1/2", "1", "2", "4", "8", "CPM"]
    return table(head, [row(name) for name in names])


def scout_table(selected: Report) -> str:
    """Every scout that competed on validation, with the winner marked."""

    def row(name: str, label: str) -> list[str]:
        report = load(STORY / "scouts" / f"{name}_val.json")
        mark = " (selected)" if report["checkpoints"]["unet"] == selected["checkpoints"]["unet"] else ""
        alone, system = report["unet_only"], report["headline"]
        return [label + mark, share(alone["nodules"]), f"{alone['fp_per_scan']:.0f}", share(system["nodules"]), f"{cpm(report):.4f}"]

    head = ["Scout", "Reached by the scout", "False spots per scan", "Found by the system", "CPM"]
    return table(head, [row(name, label) for name, label in SCOUTS.items()])


def headline_block() -> str:
    """Two sentences for the top of the README."""
    test, judge = load(STORY / "joined_test.json"), load(ACT2 / "eval_test.json")
    ours, alone = test["headline"], judge["at_chosen_threshold"]
    return (
        f"**Result on {test['scans']} held-out scans, tested once**: starting from nothing but the raw scan, the system finds "
        f"**{ours['nodules']['found']} of {ours['nodules']['total']} annotated nodules** at {ours['fp_per_scan']:.1f} false alarms per scan. "
        f"The classifier alone, working from the dataset's ready-made candidate list, finds {alone['nodules']['found']} of "
        f"{alone['nodules']['total']} at {alone['fp_per_scan']:.1f}. It uses a stricter matching rule, so the two are not the same measurement."
    )


def details_block() -> str:
    """The segmentation results of the README."""
    val, test = load(STORY / "joined_val.json"), load(STORY / "joined_test.json")
    pair = (val, test)
    rows = [
        ["Scans", *(str(r["scans"]) for r in pair)],
        ["Nodules reached by the scout alone", *(share(r["unet_only"]["nodules"]) for r in pair)],
        ["False spots per scan, scout alone", *(f"{r['unet_only']['fp_per_scan']:.1f}" for r in pair)],
        ["**Nodules found by the whole system**", *(f"**{share(r['headline']['nodules'])}**" for r in pair)],
        ["**False alarms per scan**", *(f"**{r['headline']['fp_per_scan']:.2f}**" for r in pair)],
        ["CPM", *(f"{cpm(r):.3f}" for r in pair)],
    ]
    miss = test["failure_case"]
    reason = "the scout marked it, the classifiers rejected it" if miss["unet_found"] else "the scout did not mark it"
    return "\n\n".join(
        [
            table(["", "Validation", "Held-out test (`subset9`)"], rows),
            f"The score threshold (`{test['headline']['threshold']:.4f}`) and the scoring variant were fixed on validation and applied "
            f"unchanged. With {test['headline']['nodules']['total']} test nodules, the 95% interval for the share found is "
            f"{interval(test['headline']['nodules'])}. The largest nodule missed on the test is {miss['diameter_mm']:.1f} mm wide ({reason}).",
            "Held-out test, share of nodules found at each false-alarm level:",
            froc_table(test, [test["selected_variant"]]),
            "Validation, all scoring variants of the selected scout:",
            froc_table(val, list(VARIANTS)),
            "Choice of scout on validation. The highest CPM went to the test:",
            scout_table(val),
        ]
    )


def story_block() -> str:
    """The locked result in STORY.md."""
    test = load(STORY / "joined_test.json")
    ours, alone, hero, miss = test["headline"], test["unet_only"], test["protagonist_scan"], test["failure_case"]
    found = sum(nodule["found"] for nodule in hero["nodules"])
    scout = ", ".join(f"`{unet['run_name']}` (`best.pt` SHA-256 `{unet['sha256'][:16]}…`)" for unet in networks(test))
    merge = f", merged by `{test['checkpoints']['unet']['merge']}`" if len(networks(test)) > 1 else ""
    judge = ", ".join(f"`{run['run_name']}`" for run in test["checkpoints"]["classifiers"])
    return "\n".join(
        [
            f"- **Date**: `{test['created_utc']}`, git commit `{test['git']['commit']}`, `final_test: {str(test['final_test']).lower()}`.",
            f"- **Scout**: {scout}{merge}; U-Net threshold `{test['seg_threshold']}`.",
            f"- **Judge**: {judge}; variant `{test['selected_variant']}`.",
            f"- **Score threshold**: `{ours['threshold']}`, from validation, unchanged.",
            f"- **Nodules found**: **`{share(ours['nodules'])}`** at **`{ours['fp_per_scan']:.2f}`** false alarms per scan (`{ours['false_alarms']}` on `{test['scans']}` scans).",
            f"- **Scout alone**: reaches `{share(alone['nodules'])}` with `{alone['fp_per_scan']:.1f}` false spots per scan.",
            f"- **CPM**: `{cpm(test):.4f}` (own code, without LUNA16's excluded findings; not a leaderboard score).",
            f"- **Protagonist scan**: `{hero['candidates_total']}` spots become `{hero['kept']}`; `{found} / {len(hero['nodules'])}` annotated nodules found, `{hero['false_alarms']}` false alarms.",
            f"- **Failure case** (largest missed nodule): `{miss['diameter_mm']:.1f} mm`, scan ordinal `{miss['scan_ordinal']}`, reached by the scout: `{str(miss['unet_found']).lower()}`.",
            "- `subset9` has now been used once by the classifier and once by the joined system. Any later change is reported as post-test.",
        ]
    )


BLOCKS: dict[Path, dict[str, Callable[[], str]]] = {
    ROOT / "README.md": {"headline": headline_block, "details": details_block},
    ROOT / "presentation" / "STORY.md": {"act3": story_block},
}


def fill(text: str, name: str, content: str) -> str:
    """Replace one marked block; its markers must exist exactly once."""
    pattern = re.compile(rf"(<!-- results:{name} -->\n).*?(<!-- /results:{name} -->)", re.DOTALL)
    updated, count = pattern.subn(lambda match: f"{match[1]}{content}\n{match[2]}", text)
    if count != 1:
        raise ValueError(f"expected one results:{name} block, found {count}")
    return updated


def refreshed(path: Path, blocks: Mapping[str, Callable[[], str]]) -> str:
    """The text of ``path`` with every block rebuilt from the reports."""
    text = path.read_text(encoding="utf-8")
    for name, build in blocks.items():
        text = fill(text, name, build())
    return text


def main(argv: Sequence[str] | None = None) -> int:
    """Rewrite the results blocks, or with ``--check`` only compare them."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Only verify; exit 1 when a file is out of date")
    check = parser.parse_args(argv).check
    texts = {path: refreshed(path, blocks) for path, blocks in BLOCKS.items()}
    stale = [path for path, text in texts.items() if text != path.read_text(encoding="utf-8")]
    if check:
        print("out of date: " + ", ".join(path.name for path in stale) if stale else "up to date")
        return int(bool(stale))
    for path in stale:
        path.write_text(texts[path], encoding="utf-8")
    print(f"rewrote {len(stale)} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
