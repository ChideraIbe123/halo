**Rules that were met, for comparison.**

| date | experiment | rule as logged | numbers | outcome | source: section of project_logs/DECISIONS.md |
|---|---|---|---|---|---|
| 2026-12-02 | v3u (v3's data with every old-name row kept) | end-game rule: chosen on the pooled 257, one try | 196 against 190 | met; v3u replaces v3 | 2026-12-02, night. v3u is the model going forward |
| 2026-12-03 | Three-way size vote, versions B, C and D | wrapper rule: beats v3u on dev unseen objects, not below it on the second dev set, ahead on the pooled 257 by 8 or more | B 211, C 214, D 213 against 196; second dev 52 against 51 | met; closed as a candidate on 2026-12-04 (it needs a second trained adapter) | 2026-12-03, morning; 2026-12-04, afternoon |
| 2026-12-03 | Self-splice on v3u | wrapper rule, as above | 207 against 196 of 257; 62 against 52 on dev unseen objects; 52 against 51 on the second dev set | met; official entry | 2026-12-03, evening, outcomes |
| 2026-12-04 | Donor vote on dev | replaces the self-splice only if it beats it on dev unseen objects (62), is not below it on dev2 (52) and reaches 215 on the pooled 257 | 215 of 257; 70 on dev unseen objects; 52 on dev2 | met at the bar | 2026-12-04, afternoon |
| 2026-12-04 | v11 (replay rows), second rule | both seeds: tool use within 1 point of base or better and no other check more than 2 points below base | seed 0 MMLU -0.7, GSM8K 0.0, IFEval -1.0, tool +1.0; seed 1 MMLU -0.1, GSM8K -1.3, IFEval 0.0, tool 0.0 | met; v11 seed 0 is the adapter | 2026-12-04, afternoon, outcome |
| 2026-12-04 | Donor vote on set A, scored once | official only if it beats the self-splice on set A by 2 percent of the tasks or more, rounded up (5 of 210) | 157 against 147 of 210 | met; official method | 2026-12-04, night, outcome; scenespec/results/set_a_v0.json |
| 2026-12-06 | Three fast donors in place of four (no rule: a decision on run time) | none: the four-donor run took 137 minutes on 1,000 generated items, over the 2 hour limit | dev 214 against 213, set A 156 against 157, generated 654 against 653 | decision; three fast donors official | 2026-12-06, night |
| 2026-12-06 | v12 seed 0 on 1,000 new items (seed 20261208), official method | replaces v11 seed 0 only if it passes at least 15 more of the 1,000 items and its seen bucket is not more than 5 below | 679 against 662; seen bucket 444 against 440 | met; the adapter is v12 seed 0 | 2026-12-06, late, outcome; scenespec/results/confirm_v12_v0.json |

Test scenes: written by the adapter under test for the set named in each rule (dev, set A, generated items, the multi-object tests).
Source: project_logs/DECISIONS.md, collected by hand
