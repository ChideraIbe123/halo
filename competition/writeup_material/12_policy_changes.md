| kind of change | sentences | kept (verified through stage 3) | scripted controller, percent | policy nall_s0, percent | policy nall_s1, percent | policy, mean percent |
|---|---|---|---|---|---|---|
| Seed task (same sentence) | 100 | 98 | 100.0 | 89.8 | 90.8 | 90.3 |
| Same task, reworded sentence | 100 | 95 | 100.0 | 89.5 | 93.7 | 91.6 |
| Same object, different target | 100 | 93 | 100.0 | 88.2 | 87.1 | 87.7 |
| New object, same target | 100 | 98 | 92.9 | 73.5 | 77.6 | 75.5 |

Descriptive report, no pass or fail rule. Scenes written by the official model; the policy was trained on scenes written by the earlier v11 adapter. Success is the stage 4 test.
Where the test scenes came from: every scene here was written by the official model (v12 seed 0 with the donor vote) for the seed sentence or its changed version, and kept when it passed stages 1 to 3; no scene was filtered on stage 4.
Source: scenespec/results/policy_changes_v0.json (scenespec/policy/changes.py).
