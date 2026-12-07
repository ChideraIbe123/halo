| writer | items | parsable answers | most common object position | share with it, percent | most common target position | share with it, percent | share with yaw 0, percent |
|---|---|---|---|---|---|---|---|
| Base Gemma, plain prompt | 1,000 generated items, seed 20261206 | 917 of 1000 | (0.4, 0.1) | 64.1 | (0.6, -0.1) | 48.6 | 89.0 |
| Base Gemma, few-shot prompt (saved for the unseen names only) | 1,000 generated items, seed 20261206 | 498 of 500 | (0.4, -0.2) | 70.1 | (0.55, 0.1) | 41.2 | 100.0 |
| Our model: v11 adapter alone | 1,000 generated items, seed 20261206 | 990 of 1000 | (0.42, -0.16) | 46.2 | (0.58, 0.12) | 26.2 | 95.7 |
| Our model: v11 adapter with the donor vote | 1,000 generated items, seed 20261206 | 994 of 1000 | (0.42, -0.16) | 42.7 | (0.58, 0.12) | 27.6 | 95.8 |
| gpt-6.2-sol, plain prompt | 1,000 generated items, seed 20261206 | 999 of 1000 | (0.42, -0.16) | 14.2 | (0.58, 0.12) | 12.9 | 79.3 |
| gpt-6.2-sol, few-shot prompt | 1,000 generated items, seed 20261206 | 995 of 1000 | (0.42, -0.2) | 82.7 | (0.58, 0.15) | 71.2 | 99.5 |
| grok-4.7, plain prompt | 1,000 generated items, seed 20261206 | 1000 of 1000 | (0.4, -0.15) | 15.8 | (0.58, 0.14) | 23.0 | 7.9 |
| grok-4.7, few-shot prompt | 1,000 generated items, seed 20261206 | 996 of 1000 | (0.4, -0.18) | 31.5 | (0.58, 0.15) | 45.1 | 86.4 |
| Our current entry, with the donor vote | 1,000 generated items, seed 20261208 | 984 of 1000 | (0.42, -0.16) | 47.3 | (0.58, 0.12) | 27.0 | 98.9 |
| Our model: v11 adapter with the donor vote | 6,000 scale run sentences | 5967 of 6000 | (0.42, -0.16) | 29.2 | (0.58, 0.12) | 31.9 | 97.5 |

Where the scenes came from: saved answers of each writer to the same task sentences; no scene was filtered by a check. Base Gemma's few-shot answers are saved only for the 500 items with unseen names.
Source: scenespec/results/layout_sameness_v0.json (scenespec/policy/sameness.py).
