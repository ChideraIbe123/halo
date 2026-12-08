| policy | neutral test, percent | passed of 500 | yaw 0, percent | yaw drawn, percent | test set one, percent |
|---|---|---|---|---|---|
| Scripted controller (ceiling) | 86.4 | 432 | 85.8 | 87.0 | 100 (by selection) |
| Policy from base Gemma's scenes, plain prompt (1,091 recordings) | 12.0 | 60 | 14.6 | 9.2 | 11.6 |
| Policy from base Gemma's scenes, few-shot prompt (1,563 recordings) | 3.6 | 18 | 6.9 | 0.0 | 63.6 |
| Policy from our model's scenes, same 2,000 sentences (1,773 recordings) | 3.2 | 16 | 5.7 | 0.4 | 79.0 |
| All scenes policy, seed 0 (4,583 recordings of our model's scenes) | 6.8 | 34 | 12.6 | 0.4 | 79.0 |
| All scenes policy, seed 1 (4,583 recordings of our model's scenes) | 4.6 | 23 | 8.0 | 0.8 | 80.2 |

Test scenes: 500 scenes that no model wrote; names in no training scene of any policy here, sizes drawn inside the reference range on file, targets from the reviewed target list, positions drawn at random; kept when the v0 checker passes stages 1 to 3.
Drawn 660, kept 500. Yaw 0: 261 scenes; yaw drawn: 239 scenes. Test set one, for comparison, was built from scenes our own model wrote.
Descriptive report, no pass or fail rule. Source: scenespec/results/policy_neutral_v0.json (scenespec/policy/neutral.py).

Withdrawn (2026-12-07): the earlier claim that the scenes our model writes train a usable policy. These numbers were measured on scenes our model laid out; the neutral tests are the ones that count.
