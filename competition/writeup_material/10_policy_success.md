Measured on scenes our model laid out; not a scaling result. The numbers to quote are in 17_policy_retest.md.

| training scenes | test set one: seed 0 | seed 1 | mean | test set two: seed 0 | seed 1 | mean |
|---|---|---|---|---|---|---|
| 50 | 60.2 | 71.8 | 66.0 | 57.7 | 68.3 | 63.0 |
| 200 | 75.2 | 77.8 | 76.5 | 75.7 | 79.7 | 77.7 |
| 1000 | 82.6 | 75.4 | 79.0 | 88.7 | 86.0 | 87.3 |
| 4583 | 79.0 | 80.2 | 79.6 | 89.0 | 92.0 | 90.5 |
| scripted controller (ceiling, by selection) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

Percent of scenes where the learned policy passes the stage 4 test, closed loop. Test set one: 500 scenes with object names in no training scene. Test set two: 300 scenes with training names in new layouts.
Rule: worth showing only if the policy trained on all scenes succeeds on half or more of test set one, and beats the 50 scene policy there by 15 points or more. All scenes 79.6, 50 scenes 66.0, gain 13.6 points (mean of two seeds): not met.
Where the test scenes came from: both test sets are scale-run scenes written by our own model (the v11 adapter with the fast donors) in which the scripted controller succeeded. That favours a policy trained on our model's scenes; the neutral test (14_policy_neutral.md) uses scenes no model wrote.
Source: scenespec/results/policy_v0.json (scenespec/policy/report.py).

Withdrawn (2026-12-07): the earlier claim that the scenes our model writes train a usable policy. These numbers were measured on scenes our model laid out; the neutral tests are the ones that count.
