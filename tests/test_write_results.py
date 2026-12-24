"""The published results are generated from the recorded reports, never typed."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "write_results.py"
spec = importlib.util.spec_from_file_location("write_results", SCRIPT)
write_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(write_results)

PAGE = "before\n<!-- results:demo -->\nold\n<!-- /results:demo -->\nafter\n"


def test_fill_replaces_only_the_marked_block() -> None:
    assert write_results.fill(PAGE, "demo", "new") == PAGE.replace("old", "new")


def test_fill_keeps_backslashes_and_group_markers_literally() -> None:
    assert r"\1 \g<2>" in write_results.fill(PAGE, "demo", r"\1 \g<2>")


@pytest.mark.parametrize("text", ["no markers", PAGE + PAGE])
def test_fill_needs_exactly_one_block(text: str) -> None:
    with pytest.raises(ValueError, match="expected one results:demo block"):
        write_results.fill(text, "demo", "new")


def test_table_has_one_separator_per_column() -> None:
    assert write_results.table(["a", "b"], [["1", "2"]]) == "| a | b |\n| --- | --- |\n| 1 | 2 |"


def test_interval_is_the_wilson_interval() -> None:
    assert write_results.interval({"found": 50, "total": 100}) == "40% to 60%"


def test_networks_reads_one_or_several_unets() -> None:
    single = {"checkpoints": {"unet": {"run_name": "x", "sha256": "0"}}}
    several = {"checkpoints": {"unet": {"merge": "mean", "members": [{"run_name": "x"}, {"run_name": "y"}]}}}
    assert [len(write_results.networks(report)) for report in (single, several)] == [1, 2]


def test_check_reports_a_stale_file_without_changing_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    page = tmp_path / "README.md"
    page.write_text(PAGE, encoding="utf-8")
    monkeypatch.setattr(write_results, "BLOCKS", {page: {"demo": lambda: "new"}})
    assert write_results.main(["--check"]) == 1
    assert page.read_text(encoding="utf-8") == PAGE
    assert write_results.main([]) == 0
    assert write_results.main(["--check"]) == 0


def test_the_published_numbers_equal_the_recorded_reports() -> None:
    assert write_results.main(["--check"]) == 0
