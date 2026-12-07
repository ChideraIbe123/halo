# Multi-object extension (spec v1): passed of 300 test items, checker v1 stages 1 to 3

| test | system | all | clutter | two | training_names | held_out_name | training_names, clutter | training_names, two | held_out_name, clutter | held_out_name, two | stage 4 passes (all) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| first (same grammar as training) | Base Gemma, plain v1 prompt | 1 / 300 | 1 / 150 | 0 / 150 | 0 / 150 | 1 / 150 | 0 / 75 | 0 / 75 | 1 / 75 | 0 / 75 | 1 |
| first (same grammar as training) | Base Gemma, few-shot v1 prompt | 6 / 300 | 2 / 150 | 4 / 150 | 1 / 150 | 5 / 150 | 0 / 75 | 1 / 75 | 2 / 75 | 3 / 75 | 6 |
| first (same grammar as training) | Ours: adapter tuned on v12 plus 6,000 v1 rows, plain v1 prompt | 168 / 300 | 79 / 150 | 89 / 150 | 115 / 150 | 53 / 150 | 51 / 75 | 64 / 75 | 28 / 75 | 25 / 75 | 134 |
| first (same grammar as training) | gpt-6.2-sol, few-shot v1 prompt (context) | 122 / 300 | 57 / 150 | 65 / 150 | 65 / 150 | 57 / 150 | 30 / 75 | 35 / 75 | 27 / 75 | 30 / 75 | 108 |
| first (same grammar as training) | grok-4.7, few-shot v1 prompt (context) | 84 / 300 | 35 / 150 | 49 / 150 | 46 / 150 | 38 / 150 | 16 / 75 | 30 / 75 | 19 / 75 | 19 / 75 | 73 |
| second (templates in no training row; the one that counts) | Base Gemma, few-shot v1 prompt | 14 / 300 | 4 / 150 | 10 / 150 | 10 / 150 | 4 / 150 | 4 / 75 | 6 / 75 | 0 / 75 | 4 / 75 | 13 |
| second (templates in no training row; the one that counts) | Ours: adapter tuned on v12 plus 6,000 v1 rows, plain v1 prompt | 155 / 300 | 71 / 150 | 84 / 150 | 104 / 150 | 51 / 150 | 48 / 75 | 56 / 75 | 23 / 75 | 28 / 75 | 125 |

| Overlap with the 6,000 v1 training rows | items | exact | near | names changed only | template shared | same object name set | same task name set | shares a name pair |
|---|---|---|---|---|---|---|---|---|
| test v1 (same grammar as training) | 300 | 0 | 0 | 21 | 169 | 0 | 49 | 2 |
| test v1b (templates in no training row) | 300 | 0 | 0 | 0 | 0 | 0 | 49 | 1 |

Sources: scenespec/results/multi_v1_v0.json, scenespec/results/multi_v1_contamination.json. Near duplicate: not exact, word-set Jaccard 0.8 or more. Template: the sentence with object names and the target phrase replaced by placeholders. An extension; the entry is not touched.
