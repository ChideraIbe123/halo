# Writeup material (data only)

Rebuilt by `python -m scenespec.analysis.writeup_material`. Each table names its source under it. Cells marked `pending` wait for a running job.

| File | What | Bytes |
|---|---|---|
| `1_base_vs_ours.csv` | Base Gemma against ours on dev, set A and both sets of 1,000 generated items (chart, data) | 393 |
| `1_base_vs_ours.md` | Base Gemma against ours on dev, set A and both sets of 1,000 generated items (chart, data) | 866 |
| `1_base_vs_ours.png` | Base Gemma against ours on dev, set A and both sets of 1,000 generated items (chart, data) | 76486 |
| `2_leaderboard.csv` | Leaderboard with cost per scene (table, chart) | 1888 |
| `2_leaderboard.md` | Leaderboard with cost per scene (table, chart) | 2832 |
| `2_leaderboard.png` | Leaderboard with cost per scene (table, chart) | 280904 |
| `3_data_story.csv` | Data story: rows of each kind in v11, v12 and v13 | 730 |
| `3_data_story.md` | Data story: rows of each kind in v11, v12 and v13 | 1027 |
| `4_rules_met.csv` | Rules that were met | 2334 |
| `4_rules_met.md` | Rules that were met | 2529 |
| `4_rules_not_met.csv` | Every experiment that did not meet its rule | 6198 |
| `4_rules_not_met.md` | Every experiment that did not meet its rule | 6555 |
| `5_pictures/01_droid_01164.jpg` | 12 verified scenes that pass stage 4 | 25343 |
| `5_pictures/02_droid_00186.jpg` | 12 verified scenes that pass stage 4 | 31118 |
| `5_pictures/03_droid_03077.jpg` | 12 verified scenes that pass stage 4 | 27983 |
| `5_pictures/04_droid_03233.jpg` | 12 verified scenes that pass stage 4 | 28610 |
| `5_pictures/05_droid_00935.jpg` | 12 verified scenes that pass stage 4 | 34512 |
| `5_pictures/06_droid_01434.jpg` | 12 verified scenes that pass stage 4 | 27995 |
| `5_pictures/07_droid_02463.jpg` | 12 verified scenes that pass stage 4 | 26391 |
| `5_pictures/08_droid_03554.jpg` | 12 verified scenes that pass stage 4 | 27248 |
| `5_pictures/09_gen_20261207_01352.jpg` | 12 verified scenes that pass stage 4 | 31263 |
| `5_pictures/10_gen_20261207_00806.jpg` | 12 verified scenes that pass stage 4 | 34723 |
| `5_pictures/11_gen_20261207_00744.jpg` | 12 verified scenes that pass stage 4 | 31714 |
| `5_pictures/12_droid_00746.jpg` | 12 verified scenes that pass stage 4 | 32856 |
| `5_pictures.csv` | 12 verified scenes that pass stage 4 | 1585 |
| `5_pictures.md` | 12 verified scenes that pass stage 4 | 1954 |
| `5_scale_montage.jpg` | Scale run montage | 264087 |
| `5_scale_run.csv` | Scale run numbers | 1071 |
| `5_scale_run.md` | Scale run numbers | 1357 |
| `6_general_checks_gemma.csv` | General checks, Gemma | 326 |
| `6_general_checks_gemma.md` | General checks, Gemma | 596 |
| `6_general_checks_ministral.csv` | General checks, Ministral (trial only) | 280 |
| `6_general_checks_ministral.md` | General checks, Ministral (trial only) | 444 |
| `6_retrain_rehearsal.csv` | Retrain rehearsal and clean reruns | 834 |
| `6_retrain_rehearsal.md` | Retrain rehearsal and clean reruns | 1052 |
| `7_contamination.csv` | Contamination table with its definitions | 927 |
| `7_contamination.md` | Contamination table with its definitions | 1877 |
| `8_platform_usage.csv` | Platform usage | 2644 |
| `8_platform_usage.md` | Platform usage | 2852 |
| `9_commands.md` | Every command: train, eval, generate fresh items | 2284 |

Added 2026-12-07 (extensions; written by their own scripts, not by `writeup_material.py`):

| File | What | Source |
|---|---|---|
| `10_policy_success.png`, `.md`, `.csv` | Policy test: success against the number of training scenes | `scenespec/results/policy_v0.json` |
| `10_policy_yield.md`, `.csv` | Policy test: usable recordings from the same 2,000 sentences | `scenespec/results/policy_v0.json` |
| `11_multi_object.png`, `.md`, `.csv` | Multi-object extension (spec v1): base, few-shot, tuned and sol on 300 items | `scenespec/results/multi_v1_v0.json` |
| `12_policy_changes.png`, `.md`, `.csv` | Policy test add-on: success on seed tasks and on three kinds of change (descriptive, no rule) | `scenespec/results/policy_changes_v0.json` |
