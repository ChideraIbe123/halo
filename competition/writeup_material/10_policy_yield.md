| system | sentences | usable recordings | policy success on test set one, percent | passed of 500 |
|---|---|---|---|---|
| base Gemma, plain prompt | 2000 | 1091 | 11.6 | 58 |
| base Gemma, few-shot prompt | 2000 | 1563 | 63.6 | 318 |
| our model (v11 seed 0 adapter, fast donors; the scale run) | 2000 | 1773 | 79.0 | 395 |

Usable recording: the answer passes stage 1, the stage 2 checks that need no size reference and stage 3, and the scripted controller does the task. Test set one was written by our model. Information only.
Source: scenespec/results/policy_v0.json, under `more`.
