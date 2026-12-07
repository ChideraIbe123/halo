# Self-improvement rounds: passed of 300 multi-object test items (checker v1 stages 1 to 3)

| test | round | all 300 | clutter 150 | two object 150 | training names 150 | held-out name 150 |
|---|---|---|---|---|---|---|
| first test (same grammar as training; batch 32) | round 0 | 167 | 80 | 87 | 114 | 53 |
| first test (same grammar as training; batch 32) | round 1 | 169 | 79 | 90 | 115 | 54 |
| second test (templates in no training row; the one that counts; batch 8) | round 0 | 155 | 71 | 84 | 104 | 51 |
| second test (templates in no training row; the one that counts; batch 8) | round 1 | 163 | 73 | 90 | 111 | 52 |

| Round 1 answers | tasks | kept | kept percent |
|---|---|---|---|
| The round 0 adapter on 4,000 new generated tasks | 4,000 | 2,664 | 66.6 |

Round 2 was not run; the rule (round 2 against round 0, 5 points) is undecided. A retrain of round 0 scored 160 on the second test (round 0: 155).
Test scenes: written by each round's adapter for 300 generated task sentences per test (our generator; held-out names from the size table's held-out part). Source: scenespec/results/multi_loop_v0.json.
