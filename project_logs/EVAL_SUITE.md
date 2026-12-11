# Eval suite (scenesuite)

Sumanth's part of the project, on branch `eval-suite`. It adds one folder, `scenesuite/`, and changes nothing in
`scenespec/`, the manifest or the Hugging Face repos.

## What it is

A framework that tests a robot policy on one task and says where it fails and whose fault each failure is.

1. **Plan.** A planner model (gpt-6.2-astra) reads the task sentence and the scene the tuned Gemma model wrote for it,
   and writes a test plan: what goes wrong with this task in the real world, as factors with levels. Code checks the
   plan and sends it back with the reasons when it is wrong.
2. **Build.** Code draws the cases. Gemma's scene supplies the objects and their sizes, code moves, turns and
   resizes them, and every scene has to pass the team's checker. A second implementation re-checks the built suite.
3. **Run.** MuJoCo runs each scene three ways: the team's scripted controller with perfect information, the same
   controller under the case's own conditions (the reference), and the policies.
4. **Report.** For every condition: did the policy drop, and did the reference drop with it? A drop the reference
   shares is a limit of the task. A drop it does not share is the policy's weakness. A search then looks for weak
   regions nobody named.

The policy can be anything that maps the environment's 24 state numbers to its 6 action numbers
(`scenesuite/policies.py`). The task can be any development task with a checked scene, or a task file of your own
(`scenesuite/tasks.py`).

## How to run it

From the repository root:

```
python -m scenesuite tasks --sample 6                 # tasks with a checked Gemma scene
python -m scenesuite plan dev_v0_0145 --key marker_in_mug     # needs OPENAI_API_KEY
python -m scenesuite build marker_in_mug
modal run scenesuite/cloud.py::run --key marker_in_mug --policies better_s0,better_s1
python -m scenesuite report marker_in_mug
python -m pytest scenesuite/tests
```

A run keeps its files in `scenesuite/runs/<key>/`: the plan with the planner's raw answers, the build record with a
fingerprint of the suite, the outcomes and the report. The suite itself is not stored. `build` makes the same scenes
again from the plan and the seed, and `report` refuses to run when the fingerprint differs.

## What a suite holds

- A pool of 200 scenes with nothing changed.
- Twelve standard conditions on one physical scale for every task (`settings.STANDARD`): reading jitter, reading
  offset, stale and late readings, table and finger-pad friction, object mass, grip force, command jitter and delay,
  calibration error, a knock before the pickup. 40 scenes per level.
- The planner's own factors for the task: scene geometry, other objects grouped from easy to hard, and measures over
  scene quantities such as how close the pickup is to a container wall. 30 scenes per level.
- A random pool of 300 scenes over every offered object the planner did not group.
- 400 scenes with two factors changed at once.

## What has been checked about the framework

| Property | How it was checked | Result |
|---|---|---|
| The package does what the research code did | Rebuild both first suites and recompute their tables | 3,470 and 3,650 cases identical; verdict tables and weak regions identical |
| A built suite is what its plan says | Independent check on every scene (`check.py`) | 0 problems in 7,120 scenes; a tampered suite is caught |
| The new runner gives the old outcomes | One scene in eight of both suites rerun on Modal | 1,781 of 1,782 policy runs the same; scripted and reference runs all the same |
| A rerun gives the same outcomes | The same 891 scenes run twice with pinned libraries | 891 of 891 identical, 40 of them on the other CPU type |
| It finds a weakness it was not told about | Two blind tests with rules frozen before training (below) | 5 of 11 planted weaknesses named, none named wrongly |
| It does not cry wolf | The same search on normal policies | 8 of 135 two-seed checks, 6 of them one unlucky seed |

### Blind tests (Dec 10)

Policies were trained with part of the training scenes left out on one side of one scene quantity, and the suite had
to say which. The rule was written and hashed before any policy of the second test existed
(`research/orchestrator/floor_rule_v5.py`). Ten normal policies (seeds 0 to 9) give the noise floor.

- Every planting that cost 16 points or more somewhere was named, except far targets (21 points in the spoon task),
  which one normal seed shows by luck.
- Five of the six misses made the policy at most 8 points worse inside the left-out region.
- Training seed alone moves results: ten normal seeds score 77% to 91% on the spoon scenes. In a 40-scene cell with
  mid-range success two seeds differ by 12 points at the median and up to 38.

So a number about one policy is solid, and a claim about a training recipe needs several seeds.

## Examples so far

| Run | Task | Policies | Note |
|---|---|---|---|
| `marker_in_mug` | put the red marker in the mug | the team's two better policies; the blind test's eight | Planned on Dec 9 with a prompt that still held findings about these two policies |
| `spoon_on_plate` | put the spoon on the white plate on the table | the same | The same |

The planner's prompt no longer holds anything about a particular policy (`plan.PROMPT_VERSION`). New examples use it.

## Limits

- Simulator only.
- The policies read 24 numbers, not images. "Sees badly" means errors added to those numbers. Lighting needs a camera
  policy.
- Every object is a box.
- One object and one target per scene, relations "in" and "on".

## Log

- **Dec 9 to 10.** Research code and both blind tests (`scenesuite/research/`, as it ran).
- **Dec 11.** Packaged as `scenesuite/`. Tasks are an input, the planner's prompt is general, a policy is any callable
  on the environment's state, library versions and the math library's kernel are pinned on Modal. Spend: 0.12 dollars
  of Modal credit for the comparison runs, nothing on OpenAI.
