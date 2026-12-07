| set | tasks | distinct sentences | exact | near duplicate | object swapped | both swapped | object names | object names in training | tasks with a training name |
|---|---|---|---|---|---|---|---|---|---|
| dev | 182 | 182 | 0 | 20 | 113 | 170 | 33 | 22 | 100 |
| dev2 | 75 | 75 | 0 | 9 | 66 | 75 | 15 | 0 | 0 |
| test | 300 | 300 | 0 | 36 | 171 | 284 | 88 | 24 | 131 |
| test: eval_seen | 80 | 80 | 0 | 26 | 51 | 75 | 42 | 21 | 50 |
| test: eval_unseen_object | 130 | 130 | 0 | 5 | 74 | 124 | 38 | 0 | 0 |
| test: eval_unseen_pair | 90 | 90 | 0 | 5 | 46 | 85 | 18 | 13 | 81 |
| fresh | 69 | 69 | 0 | 10 | 41 | 50 | 23 | 0 | 0 |
| set A | 210 | 210 | 0 | 67 | 200 | 207 | 70 | 0 | 0 |
| set B | 210 | 210 | 0 | 53 | 199 | 207 | 70 | 0 | 0 |
| generated 1,000, seed 20261206 | 1000 | 1000 | 0 | 0 | 0 | 80 | 375 | 146 | 500 |
| generated 1,000, seed 20261206: eval_seen | 500 | 500 | 0 | 0 | 0 | 39 | 146 | 146 | 500 |
| generated 1,000, seed 20261206: eval_unseen_object | 500 | 500 | 0 | 0 | 0 | 41 | 229 | 0 | 0 |
| generated 1,000, seed 20261208 | 1000 | 1000 | 0 | 1 | 0 | 88 | 375 | 146 | 500 |
| generated 1,000, seed 20261208: eval_seen | 500 | 500 | 0 | 1 | 0 | 38 | 146 | 146 | 500 |
| generated 1,000, seed 20261208: eval_unseen_object | 500 | 500 | 0 | 0 | 0 | 50 | 229 | 0 | 0 |

No scenes: task sentences and object names only.
Source: scenespec/results/contamination_v1.json (scenespec/analysis/contamination.py). Training set sft_v12.jsonl: 20679 rows, 13230 scene rows, 8206 distinct sentences, 885 with the object masked, 2934 names with a scene row. Sentences and names only; no model answer and no score. Near duplicate: not an exact match, and the word-set Jaccard similarity with a training sentence is 0.8 or more, on sentences in lower case with punctuation removed. Object swapped: not an exact match, and equal to a training sentence once each side's own object phrase is replaced by a placeholder.
