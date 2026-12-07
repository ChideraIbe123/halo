**General ability with no scene prompt, exact-match checks.**

| model | MMLU of 1,000 | GSM8K of 300 | IFEval of 200 | tool calls of 200 |
|---|---|---|---|---|
| Base Gemma 4 26B | 820 | 293 | 169 | 166 |
| Needed by the rule (tool within 1 point of base, others within 2) | 800 | 287 | 165 | 164 |
| v11 seed 0 | 813 | 293 | 167 | 168 |
| v12 seed 0 | 816 | 293 | 170 | 166 |
| v12 seed 1 | 811 | 293 | 170 | 168 |
| v13 seed 0 and seed 1 | not run | not run | not run | not run |

No scenes: MMLU, GSM8K, IFEval and tool-call prompts with no scene content.
Source: scenespec/results/general_check_v12.json; the bar: scenespec/results/v12_v0.json (general_checks_rule)
