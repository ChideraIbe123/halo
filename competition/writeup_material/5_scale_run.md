| measure | value |
|---|---|
| Task sentences | 6000 |
| of which DROID task labels | 4012 |
| of which generated, new objects | 1988 |
| Distinct object names | 2229 |
| Tasks with a name not in the training list | 3256 |
| Stage 1 passed: strict JSON and bounds | 5967 |
| Stage 2 passed: checks without a size reference | 5826 |
| Stage 3 passed: compiles and settles | 5957 |
| Verified, all three | 5826 |
| Verified, percent | 97.1 |
| Stage 4 judged (scripted controller) | 5482 |
| Stage 4 passed | 5383 |
| Stage 4 no verdict (pen, pencil, straw, chopstick) | 344 |
| Object size taken from the donors | 2862 |
| DROID: verified of scenes | 3907 of 4012 |
| Generated: verified of scenes | 1919 of 1988 |
| Training name: verified of scenes | 2686 of 2744 |
| Other name: verified of scenes | 3140 of 3256 |
| GPU hours (3 H200 jobs) | 2.6 |
| Dollars, GPU and CPU | 14.2 |
| Dollars per verified scene | 0.0024 |
| Dollars per stage 4 scene | 0.0026 |
| Failed check: object_fits_target | 79 |
| Failed check: stage1 out_of_bounds | 33 |
| Failed check: graspable_width | 13 |
| Failed check: compiles | 9 |
| Failed check: not_in_goal_at_start | 3 |
| Failed check: object_clear_of_target_at_start | 1 |

Scenes: written by the v11 seed 0 adapter with the fast donors for 6,000 task sentences (DROID labels and generated).
Source: scenespec/results/scenes_at_scale_v0.json (answers by the v11 seed 0 adapter with three fast donors; checks with no size reference)
