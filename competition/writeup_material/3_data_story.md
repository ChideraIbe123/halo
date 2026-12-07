| kind of row | v11 | v12 | v13 (for information) |
|---|---|---|---|
| Scene rows of v11 (answers that pass the checker, 146 object names) | 7767 | 7767 | 7767 |
| Scene rows for further names (name swapped into a training row, size from the size table) | 0 | 5463 | 14463 |
| Fit rows (object only just fits its container) | 0 | 0 | 1885 |
| Size rows (direct size question, typical size) | 0 | 5186 | 5186 |
| Range rows (smallest and largest typical size) | 0 | 0 | 5186 |
| Replay rows (public prompts, base Gemma's own answers) | 962 | 2263 | 4154 |
| Total rows | 8729 | 20679 | 38641 |
| Replay share, percent | 11.0 | 10.9 | 10.8 |
| Object names with a scene row | 146 | 2934 | 2934 |
| Held-out names of the size table in any row |  | 0 | 0 |
| Status | entry until 2026-12-06 | entry now (seed 0) | experiment: rule not met (set A) |

No test scenes: counts of training rows.
Source: scenespec/data/sft_v11_summary.json, sft_v12_summary.json, sft_v13_summary.json; names with a scene row: scenespec/data/train_names_v3u.json (146) and train_names_v12.json
