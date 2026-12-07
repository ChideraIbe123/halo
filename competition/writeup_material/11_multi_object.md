# Multi-object extension (spec v1): passed of the 300 test items, checker v1 stages 1 to 3

| system | all | clutter | two | training_names | held_out_name | training_names, clutter | training_names, two | held_out_name, clutter | held_out_name, two | stage 4 passes (all) |
|---|---|---|---|---|---|---|---|---|---|---|
| Base Gemma, plain v1 prompt | 1 / 300 | 1 / 150 | 0 / 150 | 0 / 150 | 1 / 150 | 0 / 75 | 0 / 75 | 1 / 75 | 0 / 75 | 1 |
| Base Gemma, few-shot v1 prompt | 6 / 300 | 2 / 150 | 4 / 150 | 1 / 150 | 5 / 150 | 0 / 75 | 1 / 75 | 2 / 75 | 3 / 75 | 6 |
| Ours: adapter tuned on v12 plus 6,000 v1 rows, plain v1 prompt | 168 / 300 | 79 / 150 | 89 / 150 | 115 / 150 | 53 / 150 | 51 / 75 | 64 / 75 | 28 / 75 | 25 / 75 | 134 |
| gpt-6.2-sol, few-shot v1 prompt (context) | 122 / 300 | 57 / 150 | 65 / 150 | 65 / 150 | 57 / 150 | 30 / 75 | 35 / 75 | 27 / 75 | 30 / 75 | 108 |

Source: scenespec/results/multi_v1_v0.json. An extension; the entry is not touched. grok not run (xAI cap 0).
