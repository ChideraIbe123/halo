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

## Where Halo comes in

| Step | What runs it | Halo |
|---|---|---|
| Training the scene writer | Halo SFT, a LoRA on Gemma 4 26B-A4B: the team's entry | Yes |
| The scene of a development task | The entry's saved answers, made in the Halo image | The Halo-trained model |
| The scene of a new sentence | `scenesuite/gemma.py`: the entry's own model code in the Halo image on a Modal GPU, with base Gemma's answer checked beside it | The Halo-trained model, live. Run on Dec 11 for five new sentences: a usable scene for 5 of 5 (base Gemma 2 of 5), about 0.64 dollars of GPU time |
| The planner | An OpenAI model (gpt-6.2-astra, or gpt-6.2-sol) | No |
| Building, checking, simulating, reporting | Python, and MuJoCo on Modal CPUs | No |
| The policies under test | Small networks trained with the team's own code, and a hand-written controller | No |

The suite depends on Halo through the model that writes its scenes, and nowhere else. The suite's own steps train
nothing. The one place left where Halo could carry more is the planner: a Gemma planner post-trained with Halo on
accepted plans would replace the outside model. That has not been started.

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
| It runs on tasks it was not built around | Four tasks drawn by a seeded rule, planned with the general prompt | All four run end to end. They exposed three bugs in code that had only seen the first two tasks; each is fixed with a test (log, Dec 11) |
| It runs on a policy of another kind | A hand-written closed-loop controller (`policies.Feedback`) beside the trained networks | Its reports differ where its design says they should (below) |
| Two draws of one plan give the same verdicts | Six tasks, two kinds of policy, each suite drawn twice with fresh scenes: 12 reports | The draws agree on affected or not in 849 of 874 cells (97.1%). In the 25 that differ, success is above 70%: they sit at the edge of the rule |
| A weak region is real, not an artefact of the search | Regions found on the first draw, tested on the second's fresh scenes | 40 of 44 confirmed |
| The result does not hang on what the planner was told | The first two tasks planned again with the general prompt, which says nothing about a policy | Same weak region (objects under 1.6 cm tall: 24.5% against 22.7%), and the planner again wrote a pickup beside the mug's wall (below) |
| The planner can be swapped | The cube task planned by gpt-6.2-sol (`plan --model`), a cheaper model | Accepted on the first call for 0.14 dollars against 0.53; passes the trial build; 3,410 scenes, 0 problems. Built, not run |
| The package does what the research code did | Rebuild both first suites and recompute their tables | 3,470 and 3,650 cases identical; verdict tables, weak regions, the blind-test score and the seed gap identical |
| A built suite is what its plan says | Independent check on every scene (`check.py`) | 0 problems in every suite used; it caught the one builder slip that got that far |
| The new runner gives the old outcomes | One scene in eight of both first suites rerun on Modal | 1,781 of 1,782 policy runs the same; scripted and reference runs all the same |
| A rerun gives the same outcomes | The same 891 scenes run twice with pinned libraries | 891 of 891 identical, 40 of them on the other CPU type |
| It finds a weakness it was not told about | Blind tests with rules frozen before training (below) | Dec 10 pools: 5 of 11 planted weaknesses named, none named wrongly. Two new tasks: 2 named, 1 flagged under another quantity |
| It does not cry wolf | The same search on pairs of normal policies | Dec 10 pools: 8 of 135 checks, 6 of them one unlucky seed. Two new tasks: 0 of 90 |

### Two kinds of policy on six tasks (Dec 11)

`scenesuite/runs/scorecard_three.txt` holds the table. What it shows:

- Table friction and object mass affect neither kind of policy on five of the six tasks. The exception is the tall
  toothpaste tube that has to go into a narrow cup: a grippier table and a heavier tube cost the networks about 20
  points each, and a heavier tube costs the hand-written controller 26.
- Late commands: the networks finish with more time on every task (slow, not wrong, from 5 frames). The hand-written
  controller is untouched at 5 frames and drops at 8 frames on five of the six tasks, to under 9% on four of them.
- Late readings (0.67 s) break the hand-written controller on every task (0%). It checks the object's height after
  the lift, reads the old height, and starts over. The networks are unaffected on five tasks.
- A knock: the hand-written controller follows the object to the grasp and copes up to 6 cm on the toy and cube
  tasks, where the networks drop to 41% and 3%. On the marker and toothpaste tasks the object falls over and nobody
  copes.
- A reading offset or a calibration error of 2 to 3 cm is a limit both kinds share with the reference.
- Small, thin and low objects are the weak region of both kinds on every task, and it holds on fresh scenes.
- The planner's own task factors found something for the networks on five of the six tasks: a pickup beside the
  mug's wall, a small cube, a cube turned corner first, a lift that has to come before the carry, a cup mouth near
  the fit limit, a small block.
- With nothing changed the networks solve 99% to 100% on five tasks and 91% on the toothpaste task. The
  hand-written controller solves 100% on all six.

The first draw's search overstates a region. An object under 1.5 cm tall was found at 49.5% on the toy task and
measured at 54.5% on fresh scenes. The report gives the fresh number.

### Does the result hang on what the planner was told? (Dec 11)

The first two plans were written on Dec 9 with a prompt that named two policies' known weak spot (thin, low
objects). Both tasks were planned again with the general prompt (`marker_in_mug_general`, `spoon_on_plate_general`).

- Standard conditions: the verdicts agree with the first plans' in 96% to 100% of cells, as two draws of one plan do.
- Marker task: the new plan did not group thin objects, and the random pool with the region search still finds the
  region (under 1.6 cm tall: 24.5% against 98.6% elsewhere; first plan 22.7% against 99.1%). The planner again
  wrote a factor for a pickup tight beside the mug's wall, and it again shows an effect.
- Spoon task: the new plan groups thin blades and narrow picks on its own, and that group is weak.

### A follow-up round (Dec 11)

A report writes its findings as plain lines. `plan --findings` gives them to the planner, and the suite built from
that plan keeps the planner's levels for the standard conditions. Tried once, on the toy task for the networks
(`toy_in_bowl_0011_followup`): accepted on the first call. The planner placed levels around the first round's
breaking points and the second round measured them:

- reading jitter: 100% at 1 to 2 cm, 88% just below 3 cm, 75% at 3 cm, 30% above;
- late commands: 90% just below the onset, 3% at 5 frames;
- a knock: 80% below 3 cm already, 3% near 12 cm;
- grip force: 77% at 0.05 to 0.08 of normal, at and below the first round's lowest level, where the first round saw
  no effect;
- its probes of the toy's own size, length and stance show no effect: the weak region is other, smaller objects.

One round with one plan; it has no second draw.

### Blind tests (Dec 10, and on two new tasks Dec 11)

Policies were trained with part of the training scenes left out on one side of one scene quantity, and the suite had
to say which. The rule was written and hashed before any policy of the second test existed
(`scenesuite/tests/frozen/floor_rule_v5.py`, checked against its recorded hash by a test). Ten normal policies
(seeds 0 to 9) give the noise floor. `python -m scenesuite planted` scores any run with that rule.

- Dec 10, three pools: every planting that cost 16 points or more somewhere was named, except far targets (21 points
  in the spoon task), which one normal seed shows by luck. Five of the six misses made the policy at most 8 points
  worse inside the left-out region.
- Dec 11, the toy and cube tasks, same rule, nothing tuned: 2 of 11 named (tall objects, a short carry), 1 flagged
  under another quantity (low targets: every scene of the cube task has a low target, so the quantity cannot be
  named there). Plantings that cost 17 to 29 points there were missed: far targets, narrow objects, a turned
  object. The normal seeds differ more on these tasks (63% to 86% on the cube task), so the floor is
  higher. No false alarm in 90 checks.
- Training seed alone moves results: ten normal seeds score 77% to 91% on the spoon scenes. In a 40-scene cell with
  mid-range success two seeds differ by 12 points at the median and up to 38.

So a number about one policy is solid, and a claim about a training recipe needs more than two seeds. More scenes
do not help there: the differences between seeds are real, not sampling noise.

## Examples so far

| Run | Task | Chosen | Planned with |
|---|---|---|---|
| `marker_in_mug` | put the red marker in the mug | by hand, Dec 9 | an earlier prompt that still held findings about two policies |
| `spoon_on_plate` | put the spoon on the white plate on the table | by hand, Dec 9 | the same |
| `toy_in_bowl_0011` | put the purple toy in the white bowl | seeded draw, Dec 11 | the general prompt |
| `cube_on_block_0115` | put the orange cube on the yellow block | seeded draw | the general prompt |
| `toothpaste_in_cup_2001` | put the toothpaste in the metal cup | seeded draw | the general prompt |
| `block_on_tray_0100` | put the pink block on the wooden tray | seeded draw | the general prompt |
| `marker_in_mug_general`, `spoon_on_plate_general` | the first two tasks | | the general prompt |
| `toy_in_bowl_0011_followup` | the toy task again | | the general prompt with the first round's findings |
| `cube_on_block_0115_sol` | the cube task again | | the general prompt, planner gpt-6.2-sol; built, not run |

The six tasks each have a second draw (`<run>_draw2`). Policies in tag `three`: the team's two better networks
(`better_s0`, `better_s1`) and the hand-written controller. Tag `planted` holds the 32 policies of the blind tests on
undisturbed scenes. Tags `main` and `blind1` on the first two runs are the Dec 10 outcomes.

The seeded rule for new tasks: shuffle the 220 tasks with a checked scene (seed 20261211) and take the first two
"in" and the first two "on" tasks whose target and object were not used before.

## Limits

- Simulator only.
- The policies read 24 numbers, not images. "Sees badly" means errors added to those numbers. Lighting needs a camera
  policy.
- Every object is a box.
- One object and one target per scene, relations "in" and "on".
- Tasks come with a scene the tuned Gemma model already wrote. For a new sentence `scenesuite/gemma.py` runs the
  model live, which needs a GPU; until that has run, new sentences are untested. A task file also takes a scene
  from any other source.
- A cell within about 5 points of the pool with nothing changed can flip between draws. The report marks those.
- Telling two training recipes apart takes more than two seeds each.

## Log

- **Dec 9 to 10.** Research code and both blind tests. The code as it ran is in commit c84f908; the package now reproduces its results.
- **Dec 11.** Packaged as `scenesuite/`. Tasks are an input, the planner's prompt is general, a policy is any callable
  on the environment's state, library versions and the math library's kernel are pinned on Modal.
- **Dec 11.** Two new tasks end to end, a hand-written policy, the paired comparison, the second draw inside the
  report, the scorecard.
- **Dec 11.** Two more tasks, and three bugs they exposed. (1) The tray of the block task is exactly as low as its
  real-size range allows, and a rounding margin clipped away the multiplier of 1: 474 of 3,770 cases built, none with
  nothing changed. (2) The toothpaste plan holds a factor that sets two settings at once, which the verdict table
  could not read. (3) The follow-up plan paired a stance with a shortened length, and two scenes no longer lay as
  the stance said; the independent check caught them. A plan is now accepted only after a small trial build.
- **Dec 11.** The blind test as a command (`planted`), run on two new tasks. A planner-free mode. The research
  folder retired: the package gives its results again from committed outcomes.
- **Dec 11.** The live scene step (`gemma.py`) written: the entry's `Pipeline` and donor vote in the Halo image,
  the token passed as a secret of the run. The Halo image built in the workspace (11 minutes). The run stopped
  there: Modal answers "Please add a payment method" for every GPU type in `sumanthk123`. Nothing was downloaded.
  An object name the model never wrote before now goes through planning and building (it broke both).
- **Dec 11.** The live scene step ran on an A100-80GB in the Halo image. Five sentences outside the development
  set (sponge in basket, banana on plate, wrench in box, harmonica in bowl, candle on tray): the tuned model's scene
  passes the checker for 3 and is usable for the other 2, which only lack a size range on file; base Gemma's passes
  for 1 and is usable for 2. `runs/live_scenes.jsonl` keeps every answer. The wrench task then went through the
  whole suite with two draws (`wrench_in_box_live_a506`): 3,590 scenes each, the draws agree in 74 of 74 cells. The
  networks solve 63% with nothing changed (the wrench is 0.9 cm tall), the hand-written controller 100%.
- **Dec 11.** The harmonica plan set a knock together with its direction, and the suite then held two factors for
  one setting. Such a factor now counts as the standard condition.
- **Dec 13.** The harmonica task, an object the model never wrote before, through the whole suite with two draws
  (`harmonica_in_bowl_live_6b6c`): 3,620 scenes each, no cell short. The networks solve 93% with nothing changed, the
  hand-written controller 100%. Over all 16 reports with two draws (eight tasks, two kinds of policy) the draws
  agree on affected or not in 1,140 of 1,172 cells (97.3%), and 58 of 64 weak regions hold on fresh scenes.
- **Dec 13.** Breadth mode (`breadth.py`, `gemma.py::breadth`): the planner writes many different task sentences
  and the tuned model writes a scene for every one. Run `breadth_240`: 240 sentences in eight groups, 236 read by
  the task parser, a usable scene for 171 from the tuned model (77 pass the full checker) and for 63 from base Gemma
  (27). Writing took 876 s on one A100-80GB, about 0.69 dollars: 223 s for the adapter's own 236 scenes and the rest
  for the donor answers of the 172 names outside its training list. On the 162 scenes the scripted controller
  solves, the networks solve 82% and the hand-written controller 93%; small objects are the hardest group for both
  (44% and 71%). One run, no second draw. A first attempt at batch 32 ran out of GPU memory and saved nothing.
- **Spending in all for Dec 11 to 13.** About 10 dollars of Modal credit (6.95 for the kept simulator runs, about
  2.50 of GPU time with the failed attempt, small checks) and 5.99 dollars on OpenAI for thirteen planner calls.
