# Facts sheet: every number the writeup may quote

Frozen at tag `freeze-v1` (45b0786b). Entry = adapter `Chidera123/gemma4-26b-a4b-lora-main` at revision 3e13a23c with `--self_splice --donor_vote`.
Measure everywhere unless stated: tasks whose single greedy answer passes checker stages 1 to 3. Greedy decoding: "seed" is the eval command's `--seed` (0) and does not change answers.
Set B and the fresh set: **not scored; no number exists.** The test set was scored once (section 0).

## 0. Test set: the one test run (2026-12-08, job t1, one Modal H200, eval seed 0, the judged eval command)

| system | passed / scored | percent (95% interval) | seen object /56 | unseen object /89 | unseen pair /84 | source |
|---|---|---|---|---|---|---|
| base Gemma (no --adapter) | 79 / 229 | 34.5 (28.6 to 40.9) | 18 | 39 | 22 | scenespec/results/modal/t1_base.json, t1_base_printed.jsonl |
| adapter alone (first line) | 177 / 229 | 77.3 (71.4 to 82.2) | 50 | 52 | 75 | scenespec/results/modal/t1_entry.json, t1_entry_printed.jsonl |
| self-splice (second line) | 184 / 229 | 80.3 (74.7 to 85.0) | 49 | 60 | 75 | same |
| **entry, donor vote (last line, judged)** | **194 / 229** | **84.7 (79.5 to 88.8)** | 50 | 69 | 75 | same |
| items | 300 tasks, 229 scored, 71 unsupported (no size range on file for the object or target) | | | | | scenespec/data/test_v0.jsonl |
| against dev (257) | entry 84.7 test vs 85.6 dev (0.9 points lower); base 34.5 test vs 29.2 dev | | | | | section 1 |
| run time | job 1,256.5 s: entry run 975.6 s (load 36, answers 353, strength 0.5 199, few-shot 316, direct 8), base run 266.9 s | | | | | scenespec/results/modal/t1_entry.json seconds |
| cost | about 2.01 dollars (Modal credits used 214.04 to 216.05) | | | | | modal billing summary |

## 1. Before and after (base Gemma 4 26B-A4B against the entry)

| set | items | base Gemma | entry (donor vote) | adapter alone | self-splice | seed | source |
|---|---|---|---|---|---|---|---|
| Dev (dev_v0 + dev2_v0) | 257 | 75 (29.2%) | 220 (85.6%) | 198 (77.0%) | 212 (82.5%) | eval seed 0 | scenespec/results/entry_v2.json (job m_m1); base: scenespec/results/leaderboard_v2.json |
| Held-out set A (70 names in no training set) | 210 | 59 (28.1%) | 168 (80.0%) | 171 (81.4%) | 180 (85.7%) | eval seed 0 | scenespec/results/entry_v2.json (job m_gate) |
| Generated items | 1,000 | 156 (15.6%) | 690 (69.0%) | 687 (68.7%) | 702 (70.2%) | generator seed 20261208, eval seed 0 | scenespec/results/entry_v2.json; base: scenespec/results/modal/m_g8_base.json |
| Earlier entry (v12 seed 0), generated items, for comparison | 1,000 | 156 | 679 (67.9%) | 686 | 676 | generator seed 20261208 | scenespec/results/entry_v2.json, scenespec/results/confirm_v12_v0.json |

## 2. Fresh 1,000 generated items with sol and grok (one set, seed 20261208)

| system | passed of 1,000 | seen names of 500 | unseen names of 500 | API dollars | source |
|---|---|---|---|---|---|
| Base Gemma, plain prompt | 156 | 110 | 46 | n/a | scenespec/results/modal/m_g8_base.json |
| Entry (donor vote) | 690 | 452 | 238 | n/a | scenespec/results/modal/m_gate_g8.json |
| Adapter alone | 687 | 452 | 235 | n/a | scenespec/results/modal/m_gate_g8.json |
| gpt-6.2-sol, few-shot v1 | 677 | 411 | 266 | 9.71 | scenespec/results/frontier_sol_fewshot_v1_gen8_scored.json |
| grok-4.7, few-shot v1 (first answer per task) | 567 | 346 | 221 | 12.68 | scenespec/results/frontier_grok_fewshot_v1_gen8_scored.json |

## 3. Unseen-names split

| set | split | items | base Gemma | entry | seed | source |
|---|---|---|---|---|---|---|
| Generated, seed 20261208 | seen (training names) | 500 | 110 | 452 | 20261208 | competition/writeup_material/18_api_rows_generated.md |
| Generated, seed 20261208 | unseen (229 held-out table names) | 500 | 46 (9.2%) | 238 (47.6%) | 20261208 | same |
| Held-out set A | all unseen (70 names) | 210 | 59 | 168 | eval seed 0 | scenespec/results/entry_v2.json |
| Test set, scored tasks | seen object / unseen object / unseen pair | 56 / 89 / 84 | 18 / 39 / 22 | 50 / 69 / 75 | eval seed 0 | scenespec/results/modal/t1_*.json |
| Note | unseen names of seed 20261208 are the same 229 as seed 20261206 | 229 names | | | | competition/submission.yaml limitations |

## 4. General checks (no scene prompt, exact match)

| check | items | base Gemma | entry adapter | bar of the rule | source |
|---|---|---|---|---|---|
| MMLU | 1,000 | 820 | 817 | 800 | scenespec/results/general_check_multi_v1.json |
| GSM8K (test split) | 300 | 293 | 290 | 287 | same |
| IFEval | 200 | 169 | 171 | 165 | same |
| Tool calls (glaive) | 200 | 166 | 164 | 164 (exactly on the bar) | same |

## 5. Failure bar: base Gemma's first failed check on dev

| first failed check (plain words) | count | source |
|---|---|---|
| object doesn't fit the target (stage2:object_fits_target) | 90 | scenespec/video/shots_v7.json (from scenespec/results/hf/o_base.json) |
| target size implausible (stage2:target_size_plausible) | 35 | same |
| object already in the goal (stage2:not_in_goal_at_start) | 21 | same |
| object size implausible (stage2:object_size_plausible) | 20 | same |
| not a valid output (stage1:unknown_value) | 12 | same |
| wrong kind of target for the relation (stage2:kind_matches_relation) | 4 | same |
| total failing / dev tasks | 182 / 257 | same |
| object size in range, base / entry (video size chart) | 202 of 245 (82.4%) / 235 of 254 (92.5%) | scenespec/video/shots_v7.json size_band |

## 6. The 6,000 scenes (scale run; adapter v11 seed 0 with three fast donors, not the final adapter)

| measure | value | source |
|---|---|---|
| task sentences | 6,000 (4,012 DROID labels, 1,988 generated, generator seed 20261207) | scenespec/results/scenes_at_scale_v0.json |
| distinct object names / names not in training list | 2,229 / 3,256 tasks | same |
| verified, stages 1 to 3 (checks with no size reference) | 5,826 (97.1%) | same |
| stage 4 judged / passed / no verdict | 5,482 / 5,383 / 344 | same |
| DROID verified / generated verified | 3,907 of 4,012 / 1,919 of 1,988 | same |
| GPU hours / dollars (GPU and CPU) | 2.6 (3 H200 jobs) / 14.2 | same |

## 7. Cost per scene

| measure | value | source |
|---|---|---|
| dollars per verified scene (ours) | 0.0024 | scenespec/results/scenes_at_scale_v0.json |
| dollars per stage 4 scene (ours) | 0.0026 | same |
| frontier dollars per scene (sol few-shot / grok-4.7 few-shot / astra few-shot) | 0.0098 / 0.0165 / 0.0412 | scenespec/results/leaderboard_v2.json |
| donor vote GPU time against adapter alone, dev | about 860 s against about 330 s (about 2.6x) | competition/submission.yaml limitations |

## 8. Training

| measure | value | seed | source |
|---|---|---|---|
| training rows | 26,679 (set v12 20,679 + 6,000 multi-object) | | scenespec/multi/data/sft_multi_v1.jsonl (sha256 59f5e51e...) |
| epochs | 2 | 0 | competition/submission.yaml run.command |
| training time, one H200 | 5,071.9 s (about 85 min) | 0 | project_logs/MODAL_LOG.md, job m_m1 |
| retrain from a clean copy: dev donor vote / multi-object second test | 223 of 257 / 160 of 300 | 0 | scenespec/results/entry_v2.json (job m_re3) |
| clean rerun from a fresh clone, dev | 198 / 212 / 220 (identical) | eval seed 0 | scenespec/results/entry_v2.json |
| seed spread of one recipe on dev | up to 11 of 182 | 0 and 1 | competition/submission.yaml limitations |

## 9. Multi-object extension (spec v1; not scored by the judged eval command)

| test | items | baseline | adapter | seed | source |
|---|---|---|---|---|---|
| second test (new templates) | 300 | base few-shot 14 (4.7%) | 155 (51.7%) | 20261212 | scenespec/results/entry_v2.json |
| second test: training names / held-out name | 150 / 150 | | 104 / 51 | 20261212 | competition/submission.yaml limitations |
| second test, other rows: sol few-shot / grok-4.7 few-shot | 300 | | 119 / 78 | 20261212 | project_logs/DECISIONS.md 2026-12-07 |
| first test (training grammar) | 300 | base plain 1 (0.3%), base few-shot 6 (2.0%) | 168 (56.0%) | 20261209 | competition/submission.yaml points |

## 10. Withdrawn or not to be quoted

| claim | status | source |
|---|---|---|
| "Our scenes train a usable policy" | WITHDRAWN (2026-12-07) | project_logs/DECISIONS.md line 2113 |
| 66% and 80% on policy test set one as a scaling result | WITHDRAWN as a scaling claim; kept in the folder labelled as measured on scenes our model laid out | project_logs/DECISIONS.md line 2114 |
| Self-improvement round 1 | report only as one round with a gain inside the noise; rule undecided | project_logs/DECISIONS.md line 2115 |
| Any set B or fresh set score | does not exist | this sheet |
