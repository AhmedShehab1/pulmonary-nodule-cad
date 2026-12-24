"""Guards of the joined-system CLI: final-test lock, frozen settings, run ranking, resume."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pulmonary_cad.inference.seg_candidates import SegCandidateTuple

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "evaluate_joined_system.py"


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("evaluate_joined_system", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(cli, *extra: str):
    parser = cli.build_arg_parser()
    args = parser.parse_args(["--seg-run", "run", "--classifier-group", "group", *extra])
    cli.validate_args(parser, args)
    return args


@pytest.mark.parametrize(
    "extra",
    [
        ("--split", "test"),
        ("--split", "test", "--final-test"),
        ("--split", "val", "--final-test"),
        ("--split", "val", "--settings-from", "joined_val.json"),
        ("--split", "val", "--merge", "max"),
        ("--split", "val", "--seg-run", "a", "b"),
    ],
)
def test_unsafe_flag_combinations_are_rejected(cli, extra):
    with pytest.raises(SystemExit):
        _args(cli, *extra)


def test_final_test_refuses_to_run_twice(cli, tmp_path):
    (tmp_path / "joined_test.json").write_text("{}")
    args = _args(cli, "--split", "test", "--final-test", "--settings-from", "joined_val.json")
    args.seg_run = [tmp_path]
    with pytest.raises(FileExistsError, match="runs once"):
        cli.run(args)


def test_two_unets_get_their_own_folder_and_both_checksums(cli, tmp_path):
    runs = [tmp_path / name for name in ("run_a", "run_b")]
    for run_dir in runs:
        run_dir.mkdir()
        (run_dir / "best.pt").write_bytes(run_dir.name.encode())
    args = _args(cli, "--split", "val", "--seg-run", *map(str, runs), "--merge", "max")
    assert cli.output_dir(args) == tmp_path / "joined_max"
    scout = cli.describe_scout(args.seg_run, args.merge)
    assert scout["merge"] == "max"
    assert [m["run_name"] for m in scout["members"]] == ["run_a", "run_b"]
    assert len({m["sha256"] for m in scout["members"]}) == 2


def _val_report(**changes) -> dict:
    report = {
        "split": "val",
        "checkpoints": {"unet": "a"},
        "seg_threshold": 0.5,
        "selected_variant": "top3_classifiers",
        "variants": {"top3_classifiers": {"at_threshold": {"threshold": 0.7}}},
    }
    return {**report, **changes}


def test_frozen_settings_round_trip(cli, tmp_path):
    path = tmp_path / "joined_val.json"
    path.write_text(json.dumps(_val_report()))
    assert cli.load_frozen_settings(path, {"unet": "a"}, 0.5) == ("top3_classifiers", {"top3_classifiers": 0.7})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"split": "test"}, "validation report"),
        ({"checkpoints": {"unet": "b"}}, "checkpoints differ"),
        ({"seg_threshold": 0.3}, "seg-threshold"),
    ],
)
def test_frozen_settings_reject_any_change(cli, tmp_path, changes, message):
    path = tmp_path / "joined_val.json"
    path.write_text(json.dumps(_val_report(**changes)))
    with pytest.raises(ValueError, match=message):
        cli.load_frozen_settings(path, {"unet": "a"}, 0.5)


def test_test_split_refuses_other_subsets_on_disk(cli, monkeypatch):
    monkeypatch.setattr(cli, "getSeriesSubsetMap", lambda: {"b": "subset9", "a": "subset0"})
    with pytest.raises(ValueError, match="subset0"):
        cli.split_series("test")
    monkeypatch.setattr(cli, "getSeriesSubsetMap", lambda: {"b": "subset9", "a": "subset9"})
    assert cli.split_series("test") == ["a", "b"]


def test_classifier_ranking_uses_nodule_recall_first(cli, tmp_path):
    for name, recall in (("weak", 0.5), ("strong", 0.9)):
        point = {"nodules": {"recall": recall}, "candidate_recall": 0.5, "fp_per_scan": 4.0}
        (tmp_path / name).mkdir()
        (tmp_path / name / "eval_val.json").write_text(json.dumps({"at_chosen_threshold": point}))
    assert [p.name for p in cli.rank_classifier_runs(tmp_path)] == ["strong", "weak"]


def test_interrupted_run_resumes_without_predicting_again(cli, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "getAnnotationsByUid", dict)
    calls = []

    def predict(uid):
        calls.append(uid)
        cands = [SegCandidateTuple(uid, (1.0, 2.0, 3.0), (3.0, 2.0, 1.0), 7, 0.8)] if uid == "a" else []
        return cands, np.zeros((len(cands), 3, 4), dtype=np.float32)

    first = cli.scan_results(["a", "b"], tmp_path / "scans", predict)
    again = cli.scan_results(["a", "b"], tmp_path / "scans", predict)
    assert calls == ["a", "b"]
    assert first[0].candidates == again[0].candidates
    assert again[1].views.shape == (0, 3, 4)
