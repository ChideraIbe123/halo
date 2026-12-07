**Percent of tasks whose single greedy answer passes checker stages 1 to 3. Ours: adapter v12 seed 0, the entry until 2026-12-07 (the entry now: 13_entry_now); official entry = with the donor vote of three fast donors.**

| set | base Gemma passed | base Gemma percent | adapter alone passed | adapter alone percent | official entry passed | official entry percent | tasks |
|---|---|---|---|---|---|---|---|
| Dev, 257 tasks | 75 | 29.2 | 192 | 74.7 | 213 | 82.9 | 257 |
| Held-out set A, 210 tasks | 59 | 28.1 | 161 | 76.7 | 166 | 79.0 | 210 |
| Generated items, seed 20261206, 1,000 | 168 | 16.8 | 690 | 69.0 | 689 | 68.9 | 1000 |
| New generated items, seed 20261208, 1,000 | 156 | 15.6 | 686 | 68.6 | 679 | 67.9 | 1000 |

Test scenes: written by each model for the task sentences of dev (real DROID labels and swapped names, 257), held-out set A (210, names in no training set) and generated items (our generator, 1,000 a seed).
Source: scenespec/results/leaderboard_v2.json (base Gemma on dev, set A, generated seed 20261206), scenespec/results/v12_v0.json (v12 seed 0), scenespec/results/confirm_v12_v0.json (seed 20261208)
