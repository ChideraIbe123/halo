# Writeup material (data only)

Rebuilt by `python -m scenespec.analysis.writeup_material`. Each table names its source under it. Cells marked `pending` wait for a running job.

| File | What | Bytes |
|---|---|---|
| `10_policy_success.csv` | added by its own script (see the list at the end) | 307 |
| `10_policy_success.md` | added by its own script (see the list at the end) | 1243 |
| `10_policy_success.png` | added by its own script (see the list at the end) | 68061 |
| `10_policy_yield.csv` | added by its own script (see the list at the end) | 269 |
| `10_policy_yield.md` | added by its own script (see the list at the end) | 952 |
| `11_multi_object.csv` | added by its own script (see the list at the end) | 1675 |
| `11_multi_object.md` | added by its own script (see the list at the end) | 2822 |
| `11_multi_object.png` | added by its own script (see the list at the end) | 115733 |
| `12_policy_changes.csv` | added by its own script (see the list at the end) | 394 |
| `12_policy_changes.md` | added by its own script (see the list at the end) | 980 |
| `12_policy_changes.png` | added by its own script (see the list at the end) | 50772 |
| `13_entry_now.csv` | added by its own script (see the list at the end) | 369 |
| `13_entry_now.md` | added by its own script (see the list at the end) | 1476 |
| `13_entry_now.png` | added by its own script (see the list at the end) | 71291 |
| `14_policy_neutral.csv` | added by its own script (see the list at the end) | 634 |
| `14_policy_neutral.md` | added by its own script (see the list at the end) | 1245 |
| `14_policy_neutral.png` | added by its own script (see the list at the end) | 54909 |
| `15_self_improvement.csv` | added by its own script (see the list at the end) | 430 |
| `15_self_improvement.md` | added by its own script (see the list at the end) | 1123 |
| `15_self_improvement.png` | added by its own script (see the list at the end) | 56433 |
| `1_base_vs_ours.csv` | Base Gemma against ours on dev, set A and both sets of 1,000 generated items (chart, data) | 393 |
| `1_base_vs_ours.md` | Base Gemma against ours on dev, set A and both sets of 1,000 generated items (chart, data) | 1131 |
| `1_base_vs_ours.png` | Base Gemma against ours on dev, set A and both sets of 1,000 generated items (chart, data) | 76486 |
| `2_leaderboard.csv` | Leaderboard with cost per scene (table, chart) | 1888 |
| `2_leaderboard.md` | Leaderboard with cost per scene (table, chart) | 2998 |
| `2_leaderboard.png` | Leaderboard with cost per scene (table, chart) | 280904 |
| `3_data_story.csv` | Data story: rows of each kind in v11, v12 and v13 | 730 |
| `3_data_story.md` | Data story: rows of each kind in v11, v12 and v13 | 1068 |
| `4_rules_met.csv` | Rules that were met | 2334 |
| `4_rules_met.md` | Rules that were met | 2662 |
| `4_rules_not_met.csv` | Every experiment that did not meet its rule | 6198 |
| `4_rules_not_met.md` | Every experiment that did not meet its rule | 6664 |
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
| `5_scale_run.md` | Scale run numbers | 1475 |
| `6_general_checks_gemma.csv` | General checks, Gemma | 326 |
| `6_general_checks_gemma.md` | General checks, Gemma | 672 |
| `6_general_checks_ministral.csv` | General checks, Ministral (trial only) | 280 |
| `6_general_checks_ministral.md` | General checks, Ministral (trial only) | 520 |
| `6_retrain_rehearsal.csv` | Retrain rehearsal and clean reruns | 834 |
| `6_retrain_rehearsal.md` | Retrain rehearsal and clean reruns | 1121 |
| `7_contamination.csv` | Contamination table with its definitions | 927 |
| `7_contamination.md` | Contamination table with its definitions | 1926 |
| `8_platform_usage.csv` | Platform usage | 2790 |
| `8_platform_usage.md` | Platform usage | 3000 |
| `9_commands.md` | Every command: train, eval, generate fresh items | 2289 |
| `16_layout_sameness.md`, `.csv` | How often each scene writer repeats one object position and yaw 0 (saved answers) | `scenespec/results/layout_sameness_v0.json` |
| `17_policy_retest.png`, `.md`, `.csv` | Policy retest on resampled layouts: curve, equal layouts, correction rounds, second neutral test (the numbers to quote) | `scenespec/results/policy_retest_v0.json` |
| `18_api_rows_generated.md`, `.csv` | Base Gemma, the entry, sol and grok on the same 1,000 generated items | `scenespec/results/frontier_*_gen8_scored.json` |
