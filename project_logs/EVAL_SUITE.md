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
python -m scenesuite plan dev_v0_0011                 # needs OPENAI_API_KEY; the run is named toy_in_bowl_0011
python -m scenesuite build toy_in_bowl_0011
modal run scenesuite/cloud.py::run --key toy_in_bowl_0011 --policies better_s0,better_s1
python -m scenesuite report toy_in_bowl_0011
```

A second draw of the same plan, with fresh scenes, lets the report check itself:

```
python -m scenesuite build toy_in_bowl_0011_draw2 --plan-from toy_in_bowl_0011 --seed 20261212
modal run scenesuite/cloud.py::run --key toy_in_bowl_0011_draw2 --policies better_s0,better_s1
python -m scenesuite report toy_in_bowl_0011 --second toy_in_bowl_0011_draw2
```

Also: `compare` puts two policies side by side on the same scenes, `scorecard` lines up every example, and
`python -m pytest scenesuite/tests` runs the tests.

A run keeps its files in `scenesuite/runs/<key>/`: the plan with the planner's raw answers, the build record with a
fingerprint of the suite, the outcomes and the reports. The suite itself is not stored. `build` makes the same scenes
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
| It runs on a task it was not built around | Two new tasks drawn by a seeded rule, planned with the general prompt, no code edited | Both plans accepted on the first call; 3,680 and 3,320 scenes built, no cell short, 0 problems in the independent check |
| It runs on a policy of another kind | A hand-written closed-loop controller (`policies.Feedback`) beside the trained networks | Its report differs where its design says it should (below) |
| Two draws of one plan give the same verdicts | Every example drawn twice with fresh scenes, 8 reports | The draws agree on affected or not in 562 of 576 cells (97.6%); the 14 that differ sit at the edge of the rule |
| A weak region is real, not an artefact of the search | Regions found on the first draw, tested on the second's fresh scenes | 29 of 32 confirmed |
| The package does what the research code did | Rebuild both first suites and recompute their tables | 3,470 and 3,650 cases identical; verdict tables and weak regions identical |
| A built suite is what its plan says | Independent check on every scene (`check.py`) | 0 problems in 28,240 scenes; a tampered suite is caught |
| The new runner gives the old outcomes | One scene in eight of both first suites rerun on Modal | 1,781 of 1,782 policy runs the same; scripted and reference runs all the same |
| A rerun gives the same outcomes | The same 891 scenes run twice with pinned libraries | 891 of 891 identical, 40 of them on the other CPU type |
| It finds a weakness it was not told about | Two blind tests with rules frozen before training (below) | 5 of 11 planted weaknesses named, none named wrongly |
| It does not cry wolf | The same search on normal policies | 8 of 135 two-seed checks, 6 of them one unlucky seed |

### Two kinds of policy on four tasks (Dec 11)

`scenesuite/runs/scorecard_three.txt` holds the table. What it shows:

- Stale readings, table friction and object mass affect neither kind of policy on any task.
- Late commands: the networks finish with more time on every task (slow, not wrong, from 5 frames). The hand-written
  controller fails from 8 frames on every task.
- Late readings (0.67 s) break only the hand-written controller, on every task. It checks the object's height after
  the lift, reads the old height, and starts over.
- A knock: the hand-written controller follows the object to the grasp and copes up to 6 cm on the toy and cube
  tasks, where the networks drop to 41% and 3%. On the marker task the marker falls over and nobody copes.
- A reading offset or a calibration error of 2 to 3 cm is a limit both kinds share with the reference.
- Small, thin and low objects are the weak region of both kinds on every task, and it holds on fresh scenes.
- The planner's own task factors found something for the networks on three of the four tasks: a pickup beside the
  mug's wall, a small cube, a cube turned corner first, a lift that has to come before the carry.

The first draw's search overstates a region. An object under 1.5 cm tall was found at 49.5% on the toy task and
measured at 54.5% on fresh scenes. The report gives the fresh number.

### Blind tests (Dec 10)

Policies were trained with part of the training scenes left out on one side of one scene quantity, and the suite had
to say which. The rule was written and hashed before any policy of the second test existed
(`scenesuite/tests/frozen/floor_rule_v5.py`, checked against its recorded hash by a test). Ten normal policies (seeds 0 to 9) give the noise floor.

- Every planting that cost 16 points or more somewhere was named, except far targets (21 points in the spoon task),
  which one normal seed shows by luck.
- Five of the six misses made the policy at most 8 points worse inside the left-out region.
- Training seed alone moves results: ten normal seeds score 77% to 91% on the spoon scenes. In a 40-scene cell with
  mid-range success two seeds differ by 12 points at the median and up to 38.

So a number about one policy is solid, and a claim about a training recipe needs several seeds.

## Examples so far

| Run | Task | Chosen | Planned with |
|---|---|---|---|
| `marker_in_mug` | put the red marker in the mug | by hand, Dec 9 | an earlier prompt that still held findings about two policies |
| `spoon_on_plate` | put the spoon on the white plate on the table | by hand, Dec 9 | the same |
| `toy_in_bowl_0011` | put the purple toy in the white bowl | seeded draw, Dec 11 | the general prompt |
| `cube_on_block_0115` | put the orange cube on the yellow block | seeded draw, Dec 11 | the general prompt |

Each has a second draw (`<run>_draw2`). Policies in tag `three`: the team's two better networks (`better_s0`,
`better_s1`) and the hand-written controller. Tags `main` and `blind1` on the first two runs are the Dec 10 outcomes.

The seeded rule for new tasks: shuffle the 220 tasks with a checked scene (seed 20261211) and take the first two
"in" and the first two "on" tasks whose target and object were not used before. Two of the four are run so far.

## Limits

- Simulator only.
- The policies read 24 numbers, not images. "Sees badly" means errors added to those numbers. Lighting needs a camera
  policy.
- Every object is a box.
- One object and one target per scene, relations "in" and "on".

## Log

- **Dec 9 to 10.** Research code and both blind tests. The code as it ran is in commit c84f908; the package now reproduces its results.
- **Dec 11.** Packaged as `scenesuite/`. Tasks are an input, the planner's prompt is general, a policy is any callable
  on the environment's state, library versions and the math library's kernel are pinned on Modal.
- **Dec 11.** Two new tasks end to end, a hand-written policy, the paired comparison, the second draw inside the
  report, the scorecard. Spend that day: about 2.75 dollars of Modal credit (eight suite runs with three policies at
  about 0.30 each, plus small checks) and 1.04 dollars on OpenAI for two plans.
