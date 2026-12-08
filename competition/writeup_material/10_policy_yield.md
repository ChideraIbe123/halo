The policy numbers here were measured on scenes our model laid out; not a scaling result. The comparison to quote is in 17_policy_retest.md.

| system | sentences | usable recordings | policy success on test set one (scenes our model laid out), percent | passed of 500 |
|---|---|---|---|---|
| base Gemma, plain prompt | 2000 | 1091 | 11.6 | 58 |
| base Gemma, few-shot prompt | 2000 | 1563 | 63.6 | 318 |
| our model (v11 seed 0 adapter, fast donors; the scale run) | 2000 | 1773 | 79.0 | 395 |

Usable recording: the answer passes stage 1, the stage 2 checks that need no size reference and stage 3, and the scripted controller does the task. Test set one was written by our model. Information only.
Where the test scenes came from: test set one is 500 scale-run scenes written by our own model (the v11 adapter with the fast donors) in which the scripted controller succeeded. That favours the policy trained on our model's pile; the neutral test (14_policy_neutral.md), on scenes no model wrote, is the comparison that counts.
Source: scenespec/results/policy_v0.json, under `more` (scenespec/policy/yield_table.py).

Withdrawn (2026-12-07): the earlier claim that the scenes our model writes train a usable policy. These numbers were measured on scenes our model laid out; the neutral tests are the ones that count.
