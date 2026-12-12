# Act II Recorded Run Summaries (`presentation/assets/act-2/runs/`)

This directory holds the machine-recorded JSON evidence backing Act II slides and beat tables in `presentation/STORY.md`.

## Rules
- **Populated only by tooling**: Copy files here exclusively via `scripts/collect_run_summaries.py`. Never hand-edit or hand-type metrics into these JSON files.
- **No weights or logs**: Only small JSON files are stored here — never commit `.pt` checkpoints or TensorBoard event files.
- **De-identification**: None of these files may contain raw LUNA16 `series_uid` strings (`scripts/evaluate_classifier.py` enforces this before writing).

## Files Per Run (`<run_name>/`)
| File | Producer | Contents |
| --- | --- | --- |
| `run_summary.json` | `pulmonary_cad.training.classifier` | Run config, seed, git commit, dataset split summaries (`subsets`, scan/candidate counts), best epoch, and per-epoch train/val metrics (accuracy appears only inside `accuracy_trap_context`). |
| `eval_val.json` | `scripts/evaluate_classifier.py --split val` | Validation candidate confusion counts, per-nodule recall + V2 ceiling, FROC sweep (`0.5, 1, 2, 4, 8` FP/scan), and the validation-chosen operating threshold (`<= 4` FP/scan). |
| `eval_test.json` | `scripts/evaluate_classifier.py --split test --final-test` | One-time held-out `subset9` evaluation applying the frozen validation threshold unchanged, plus de-identified `protagonist` scores and pre-registered `failure_case`. |

`index.json` at the root of this directory lists all collected runs, their completion status, comment tag, seed, and available JSON files.
