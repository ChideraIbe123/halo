Policies trained on scenes with resampled layouts, on the first neutral test (the working test)

| training scenes (resampled layouts) | seed 0, percent | seed 1, percent | mean, percent | all scenes policy before the layout fix (seed 0 / seed 1), percent |
|---|---|---|---|---|
| 50 | 2.8 | 1.6 | 2.2 |  |
| 200 | 29.8 | 30.2 | 30.0 |  |
| 1,000 | 48.2 | 54.2 | 51.2 |  |
| 4,517 | 57.0 | 61.8 | 59.4 | 6.8 / 4.6 |
| Scripted controller (ceiling) | 86.4 | 86.4 | 86.4 |  |

Where the test scenes came from: the first neutral test (seed 20261209; 660 drawn, 500 kept), 500 scenes that no model wrote (names in no training scene, sizes drawn inside the reference range, targets from the reviewed list, positions and yaw drawn at random; kept on checker stages 1 to 3).

Equal layouts for the three scene writers (one policy a pile, seed 0), on the first neutral test

| policy trained on | recordings after resampling | resampled layouts, percent | before the layout fix, percent |
|---|---|---|---|
| Base Gemma's scenes, plain prompt | 1083 | 52.0 | 12.0 |
| Base Gemma's scenes, few-shot prompt | 1539 | 54.4 | 3.6 |
| Our model's scenes, same 2,000 sentences | 1746 | 55.8 | 3.2 |

Where the test scenes came from: the first neutral test (seed 20261209; 660 drawn, 500 kept), 500 scenes that no model wrote (names in no training scene, sizes drawn inside the reference range, targets from the reviewed list, positions and yaw drawn at random; kept on checker stages 1 to 3).

Correction rounds with the scripted controller as the teacher (all scenes policies); stopped because: 5 rounds run

| round | seed 0, percent | seed 1, percent | mean, percent | training pairs (seed 0) | minutes since the first round began |
|---|---|---|---|---|---|
| 0 | 57.0 | 61.8 | 59.4 | 727379 | 0.0 |
| 1 | 58.2 | 57.6 | 57.9 | 999379 | 4.6 |
| 2 | 62.2 | 57.8 | 60.0 | 1271379 | 8.5 |
| 3 | 63.4 | 63.0 | 63.2 | 1543379 | 12.4 |
| 4 | 60.4 | 60.6 | 60.5 | 1815379 | 16.3 |
| 5 | 65.2 | 62.0 | 63.6 | 2087379 | 20.4 |

Where the test scenes came from: the first neutral test (seed 20261209; 660 drawn, 500 kept), 500 scenes that no model wrote (names in no training scene, sizes drawn inside the reference range, targets from the reviewed list, positions and yaw drawn at random; kept on checker stages 1 to 3).

Final policies on the second neutral test, run once: the numbers to quote

| final policy | second neutral test, percent | passed of 500 |
|---|---|---|
| Scripted controller (ceiling) | 87.6 | 438 |
| All scenes, resampled layouts, after the correction rounds, seed 0 | 62.0 | 310 |
| All scenes, resampled layouts, after the correction rounds, seed 1 | 57.8 | 289 |
| Base Gemma's scenes, plain prompt, resampled layouts | 53.4 | 267 |
| Base Gemma's scenes, few-shot prompt, resampled layouts | 56.4 | 282 |
| Our model's scenes, same 2,000 sentences, resampled layouts | 54.4 | 272 |

Where the test scenes came from: the second neutral test (seed 20261210; 666 drawn, 500 kept), 500 more scenes that no model wrote, built by the same rules with a new seed and names that are in neither the first neutral test nor any training scene; run once, after every policy was final.

With layouts equal, the scene writer changes the policy result by about 3 points (53.4, 56.4 and 54.4 on the second neutral test), and the entry gives no edge.

Withdrawn (2026-12-07): the earlier claim that the scenes our model writes train a usable policy. These numbers were measured on scenes our model laid out; the neutral tests are the ones that count.

Descriptive report, no pass or fail rule. Source: scenespec/results/policy_retest_v0.json (scenespec/policy/retest_report.py).
