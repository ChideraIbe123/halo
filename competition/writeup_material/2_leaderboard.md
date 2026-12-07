**Stages 1 to 3, one answer per task. Set A and generated unseen-name ranges come from the OpenAI and xAI models, which flatters those two labs there.**

| system | service | dev passed of 257 | set A passed of 210 | generated 1,000 passed | generated seen of 500 | generated unseen of 500 | generated 150-item subsample passed | dollars per scene |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 26B, plain prompt | modal | 75 | 59 | 168 | 120 | 48 | 29 |  |
| Ours: v11 seed 0 adapter alone | modal | 194 | 147 | 634 | 439 | 195 | 100 |  |
| Ours: v11 seed 0 with the self-splice | modal | 203 | 147 | 647 | 439 | 208 | 102 |  |
| Ours: v11 seed 0 with the donor vote of four donors (official entry until December 6) | modal | 213 | 157 | 653 | 439 | 214 | 103 | 0.0024 |
| Ours: v12 seed 0 adapter alone | modal | 192 | 161 | 690 | 448 | 242 |  |  |
| Ours: v12 seed 0 with the self-splice | modal | 203 | 169 | 689 | 448 | 241 |  |  |
| Ours: v12 seed 0 with the donor vote of three fast donors (official entry now) | modal | 213 | 166 | 689 | 448 | 241 |  |  |
| gpt-6.2-astra xhigh, plain prompt | openai | 154 | 144 | 569 | 340 | 229 | 90 | 0.0114 |
| gpt-6.2-astra xhigh, few-shot v1 | openai | 192 | 158 | 664 | 388 | 276 | 106 | 0.0412 |
| gpt-6.2-sol, plain prompt | openai | 171 | 170 | 606 | 370 | 236 | 99 | 0.0021 |
| gpt-6.2-sol, few-shot v1 | openai | 199 | 179 | 695 | 423 | 272 | 112 | 0.0098 |
| grok-4.7, plain prompt | xai | 172 | 166 | 571 | 350 | 221 | 87 | 0.0242 |
| grok-4.7, few-shot v1 | xai | 210 | 179 | 604 | 366 | 238 | 87 | 0.0165 |
| grok-4.3, plain prompt | xai | 109 | 98 | 264 | 170 | 94 | 47 | 0.0028 |
| grok-4.3, few-shot v1 | xai | 189 | 108 | 448 | 285 | 163 | 72 | 0.0027 |
| DeepSeek-V4-Pro (Nebius), plain prompt | nebius | 124 |  |  |  |  | 55 | 0.0088 |
| DeepSeek-V4-Pro (Nebius), few-shot v1 | nebius | 168 |  |  |  |  | 77 | 0.0061 |
| Kimi-K3.1-Pro (Nebius), plain prompt | nebius | 158 |  |  |  |  | 71 | 0.0035 |
| Kimi-K3.1-Pro (Nebius), few-shot v1 | nebius | 193 |  |  |  |  | 85 | 0.0079 |
| GLM-5.4 (Nebius), plain prompt | nebius | 133 |  |  |  |  | 57 | 0.0012 |
| GLM-5.4 (Nebius), few-shot v1 | nebius | 192 |  |  |  |  | 79 | 0.0034 |
| Nemotron-3-Ultra (Nebius), plain prompt | nebius | 92 |  |  |  |  | 45 | 0.0059 |
| Nemotron-3-Ultra (Nebius), few-shot v1 | nebius | 159 |  |  |  |  | 77 | 0.0092 |
| muse-spark-open (Nebius), plain prompt | nebius | 149 |  |  |  |  | 68 | 0.0053 |
| muse-spark-open (Nebius), few-shot v1 | nebius | 176 |  |  |  |  | 85 | 0.005 |

Test scenes: written by each listed model for the task sentences of dev, set A and the generated items of seed 20261206 (a 150-item subsample for the Nebius models).
Source: scenespec/results/leaderboard_v2.json; v12 rows from scenespec/results/v12_v0.json; our dollars per scene from scenespec/results/scenes_at_scale_v0.json (per verified scene, v11 seed 0 with three fast donors, one H200). Generated items: seed 20261206. Empty cell: not run or not recorded.
