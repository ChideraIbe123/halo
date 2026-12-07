Policies trained on scenes with resampled layouts, on the first neutral test (the working test)

| training scenes (resampled layouts) | seed 0, percent | seed 1, percent | mean, percent | all scenes policy before the layout fix (seed 0 / seed 1), percent |
|---|---|---|---|---|
| 50 | 2.8 | 1.6 | 2.2 |  |
| 200 | 29.8 | 30.2 | 30.0 |  |
| 1,000 | 48.2 | 54.2 | 51.2 |  |
| 4,517 | 57.0 | 61.8 | 59.4 | 6.8 / 4.6 |
| Scripted controller (ceiling) | 86.4 | 86.4 | 86.4 |  |

Where the test scenes came from: the first neutral test, 500 scenes that no model wrote (names in no training scene, sizes drawn inside the reference range, targets from the reviewed list, positions and yaw drawn at random; kept on checker stages 1 to 3).

Equal layouts for the three scene writers (one policy a pile, seed 0), on the first neutral test

| policy trained on | recordings after resampling | resampled layouts, percent | before the layout fix, percent |
|---|---|---|---|
| Base Gemma's scenes, plain prompt | 1083 | 52.0 | 12.0 |
| Base Gemma's scenes, few-shot prompt | 1539 | 54.4 | 3.6 |
| Our model's scenes, same 2,000 sentences | 1746 | 55.8 | 3.2 |

Where the test scenes came from: the first neutral test, 500 scenes that no model wrote (names in no training scene, sizes drawn inside the reference range, targets from the reviewed list, positions and yaw drawn at random; kept on checker stages 1 to 3).

Descriptive report, no pass or fail rule. Source: scenespec/results/policy_retest_v0.json (scenespec/policy/retest_report.py).
