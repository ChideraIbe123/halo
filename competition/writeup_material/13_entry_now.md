# The entry since 2026-12-07: passed tasks

| set | tasks | base Gemma | adapter alone | self-splice | official entry (donor vote) | official entry, percent | earlier entry (v12 seed 0), donor vote |
|---|---|---|---|---|---|---|---|
| Dev | 257 | 75 | 198 | 212 | 220 | 85.6 | 213 |
| Held-out set A | 210 | 59 | 171 | 180 | 168 | 80.0 | 166 |
| Generated items, seed 20261208 | 1000 | 156 | 687 | 702 | 690 | 69.0 | 679 |
| Multi-object second test (base = few-shot prompt; no donor vote) | 300 | 14 | 155 |  |  | 51.7 |  |

| Gate | Needed | Got |
|---|---|---|
| set a | 164 | 168 |
| generated seed 20261208 | 669 | 690 |
| rehearsal dev | 208 | 223 |
| rehearsal multi object | 150 | 160 |
| general check: mmlu | 800 | 817 |
| general check: gsm8k | 287 | 290 |
| general check: ifeval | 165 | 171 |
| general check: tool_use | 164 | 164 |

| Dev /257 and the second multi-object test /300 | alone | self-splice | donor vote | multi-object |
|---|---|---|---|---|
| Submitted adapter | 198 | 212 | 220 | 155 |
| Retrained from a clean copy | 196 | 209 | 223 | 160 |
| Clean rerun from a fresh clone | 198 | 212 | 220 | |
| Needed by the rule | | | 208 | 150 |

Test scenes: written by each adapter for the task sentences of dev (257), held-out set A (210), the generated items of seed 20261208 (1,000) and the second multi-object test (300).
Source: scenespec/results/entry_v2.json (job files m_m1, m_gate, m_re3, m_m1b), scenespec/results/general_check_multi_v1.json.
