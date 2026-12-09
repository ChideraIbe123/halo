# Notes

Running notes: what was run, what it showed, what is unverified.

## 2026-12-01. Session setup

- Repo root is `halo-private/` (branch `work`). The parent folder `~/Documents/Halo-Competition` is not a repo.
- AGENTS.md checks, all passed: `origin` is `ChideraIbe123/halo-private` and PRIVATE; `halo` is
  `whitecircle/halo`; `base_commit` is `e4048dd7cbbfbc71dacf58281fa0f9063675af9f` and an ancestor of both
  `halo/competition` and HEAD; no rule files changed between `base_commit` and the `competition` tip.
- Public fork `ChideraIbe123/halo`: `gh repo view` reports `isFork: true`, parent `whitecircle/halo`, PUBLIC,
  created 2026-12-01T23:13Z, branches `main` and `competition`. An earlier automated read said it had no parent;
  that was wrong. Not verified: that the halo-competition App is installed on the fork (the API refuses user
  tokens). Check at github.com/settings/installations.
- Session logs: Claude Code keeps them under `~/.claude/projects/`. `cleanupPeriodDays` is not set in
  `~/.claude/settings.json`, so the default retention applies. To do before the logs age out: copy them into a
  `trajectories/` folder outside the repo.

## 2026-12-01. Task 1: what `build_model` needs, and the controller (read from code, nothing run)

`rl-gym/src/rlgym/sim_replay.py:114`, `build_model(menagerie, table_top, obj_pos, obj_noun, dest_xy, relation,
dest_noun, width=None, yaw=0.0, ..., half_h=None, length=None, dest_params=None, ...)`.

- Required: `menagerie` (a `Path` to the Menagerie root), `table_top` (table height in metres, robot base at the
  origin), `obj_pos` (only x and y are used; z is `table_top + half_h + 0.002`), `obj_noun`, `dest_xy` (or `None`),
  `relation` (`"inside"`, `"on_top"`, ...), `dest_noun`.
- Object size: `width` is the full extent across the fingers, clamped to a half-width between 0.001 and 0.04 m
  (default 0.05 m wide). `half_h` overrides the noun's height. `length` is the full extent along the other axis.
- Orientation: one `yaw` in radians about z.
- **The object is always a box** of half-extents `[long_half, half_w, half_h]` (line 197). The capsule and
  cylinder entries of `SHAPES` are used only for their height.
- Target: a body `dest` fixed at `(x, y, table_top)`. A container when `relation == "inside"` or the noun is in
  `CONTAINERS` and the relation is not `"on_top"`; its size comes from `dest_params = {dest_half, dest_height,
  dest_round}` (default 0.07 / 0.06 / square, 6 mm walls). Otherwise a flat box of half-size 0.08 x 0.08 and
  half-height 0.03 (0.008 for "plate").
- Fixed by the function: Panda arm without hand plus Robotiq 2F-85, timestep 0.002, elliptic cone, impratio 10,
  5 noslip iterations, table 1.2 x 1.6 m, object friction 1.5, mass from `mass_for(noun)`.
- Returns a compiled `mujoco.MjModel`, or the `MjSpec` with `return_spec=True`. The docstring's "(model, names)"
  is wrong.

Controller:

- `src/` only replays recorded joint trajectories (`PackEnv.step` takes 7 joint targets plus a gripper value).
- A controller that plans from object and target positions exists in `rl-gym/tests/synthetic.py`: `waypoints`
  (line 37) builds a straight-line fingertip path (approach, descend, close, lift, carry, lower, open, retreat) and
  `record` (line 64) solves it with `convert_pose_dataset.ik_trajectory` at a fixed top-down orientation, asserts
  under 1 mm of IK miss, and plays it open loop.
- What it would take to use it on a fresh scene: move `waypoints` and the IK call into a library module; build
  the scene from a spec without writing a pack directory and a dummy `demo.npz` (lines 93-102); derive
  `grasp_height` and `place_height` from the spec (today the caller supplies them); turn the gripper to the
  object's yaw (today it never turns); handle cylinders and capsules once the wrapper adds them. It stays open
  loop: no retry and no collision-aware path.
- `docs/RESULTS.md:2679-2683` says the block-to-plate synthetic scene passes all five stages. Not rerun here.

Environment: `rl-gym/.venv-sim` is a `pip --target` folder (mujoco 3.17.0, no python, no numpy). It is used as
`PYTHONPATH=src:.venv-sim` with `~/Documents/Kearney/argus-lite/.venv/bin/python` (3.12, numpy 2.5.4).

`rl-gym/data/eval_outcomes.json` is the Nov 7 harness on real robot signals, not simulator output. Counted
2026-12-01: 200 episodes, 152 `rigid_pick_place`, 90 of those with `stages_best == 5`, 62 without.

## 2026-12-01. Task 2: object names, coverage, split `split_v0` (run locally, free)

Command, from the repo root:

    ~/Documents/Kearney/argus-lite/.venv/bin/python -m scenespec.tasks.build_split \
      --droid_meta ~/Documents/Kearney/argus-lite/data/droid/meta/episodes \
      --labelled_episodes scenespec/data/labelled_episodes.txt --out scenespec/data

Outputs: `scenespec/data/droid_tasks_v0.jsonl` (one row per in-scope label) and `scenespec/data/split_v0.json`.

Scope filter (`scenespec/tasks/parse.py`), over 48,536 distinct labels:

| Outcome | Labels |
|---|---|
| in scope | 5,698 |
| no pick-and-place form | 26,458 |
| target phrase not simple | 3,554 |
| object phrase not simple | 2,486 |
| target is a fixture (drawer, sink, shelf, ...) | 2,226 |
| target is a direction, not a thing | 2,187 |
| deformable object | 1,948 |
| vague object ("object", "item", ...) | 1,360 |
| target is the table | 805 |
| object equals target | 542 |
| plural object | 473 |
| deformable target | 334 |
| vague target | 203 |
| plural target | 140 |
| object is not a thing | 122 |

The 5,698 in-scope labels cover 10,543 episodes: 3,865 "in", 1,833 "on". 291 distinct object names.

Coverage by the rl-gym noun table (`SHAPES`: block, cube, marker, pen, toy, plate, bottle, container, cup, can):

| Measure | Covered | Total | Share |
|---|---|---|---|
| Distinct object names, exact match | 10 | 291 | 3% |
| Labels, exact match | 2,546 | 5,698 | 45% |
| Labels, substring match as rl-gym does it | 2,673 | 5,698 | 47% |
| Episodes, exact match | 5,771 | 10,543 | 55% |

Most common uncovered names (labels): lid 570, spoon 357, ball 116, fork 93, ring 90, plush 82, tape 79, bowl 79,
straw 59, remote 43, spatula 43, knife 40, gluestick 39, book 38, wrench 36, screwdriver 34, mug 34, shaker 30,
banana 29, box 28.

Reading: a ten-noun lookup names a shape for about half the labels and nothing for 281 names. It does not
already win on coverage. Whether its default box passes the checker is task 6.

Split `split_v0` (labels / task groups):

| Bucket | Labels | Groups | Distinct objects |
|---|---|---|---|
| train | 3,541 | 2,466 | 215 |
| eval_unseen_object | 938 | 728 | 57 |
| eval_seen | 393 | 237 | 68 |
| eval_unseen_pair | 362 | 256 | 23 |
| excluded_mentions_held_out | 330 | 254 | 66 |
| eval_unseen_target | 134 | 111 | 39 |

- 57 held-out object names. The largest: toy 450, fork 93, ring 90, remote 43, book 38, stick 24, case 19,
  lemon 18, carrot 15, cellar 15. 26 held-out pairs, for example spoon+cup, pen+bowl, block+tray.
- Checks, all clean: no held-out name in any training label, no held-out pair in training, both members of every
  held-out pair appear in training, no task group in both training and eval, no label from the 200 labelled
  episodes in training (10 of their labels are in scope).
- 8 object names appear in `eval_seen` but not in training (glue-stick, keychain, nut, peach, peeler, raspberry,
  teaspoon, trolley), because the labelled episodes were forced into `eval_seen`. To fix when the split is
  revised: move them to `eval_unseen_object`.

Parser accuracy: I read 100 random in-scope rows on an earlier pass of the parser. 2 had a wrong target
("on the shelf above", "trash can" read as "can") and 3 had a coarse head noun ("glue stick" read as "stick").
Those five patterns were then fixed; the fixed parser has not been re-sampled. Not measured: recall, meaning
in-scope labels the parser rejects. Not hand-checked by the participant.

Unverified: the DROID licence (believed CC BY 4.0) before any label text is published.

## 2026-12-01. App install confirmed, session logs saved

- The participant confirmed the halo-competition App is installed on both `ChideraIbe123/halo` and
  `ChideraIbe123/halo-private`, under "Only select repositories".
- Session logs copied to `~/Documents/Halo-Competition/trajectories/claude_projects_1201` (4.4 MB, outside the
  repo). Only this project's sessions were copied, not the other 19 project folders under `~/.claude/projects`,
  because the rules ask for the sessions used for this submission only. The session was still running, so this is
  a snapshot. Copy again at the end, then scan for secrets before submitting.

## 2026-12-01. Parser tightened, `split_v0` rebuilt, pilot picked

Picking the pilot showed two wrong targets ("sofa arm", "table outside the crate"). The parser now rejects
target phrases with words like "outside" and treats "arm" as a fixture. **These numbers replace the task 2
tables above.**

- In scope: 5,681 labels, 10,525 episodes, 287 distinct object names.
- Coverage by the rl-gym noun table, exact match: 10 of 287 names, 2,541 of 5,681 labels, 5,765 of 10,525
  episodes.
- Buckets (labels / groups): train 3,541 / 2,464; eval_unseen_object 931 / 721; eval_seen 395 / 239;
  eval_unseen_pair 362 / 256; excluded_mentions_held_out 318 / 242; eval_unseen_target 134 / 111.
- 56 held-out object names, 26 held-out pairs. All leak checks clean. The same 8 names are still in `eval_seen`
  without being in training.

Pilot: `scenespec/data/pilot_v0.jsonl`, built by `python -m scenespec.tasks.build_pilot`. 20 labels, one per
object name, each with a contract (object, target, relation): 8 unseen-object, 4 unseen-pair, 4 seen, 4 train.
12 are "in", 8 are "on". Objects with fewer than 10 labels are not eligible. `hand_checked` is false on every
row until the participant checks them.

## 2026-12-01. Scope tightened again: objects that start in or on something

**These numbers replace the earlier ones.** Command unchanged (`python -m scenespec.tasks.build_split`).

- In scope: 4,883 labels, 9,664 episodes, 276 distinct object names. 4,496 labels are now refused as
  `object_starts_on_or_in_something`.
- Coverage by the rl-gym noun table, exact match: 10 of 276 names, 2,226 of 4,883 labels, 5,428 of 9,664
  episodes.
- Buckets (labels / groups): train 3,104 / 2,219; eval_unseen_object 780 / 623; eval_seen 331 / 214;
  eval_unseen_pair 317 / 225; excluded_mentions_held_out 236 / 180; eval_unseen_target 115 / 104.
- 54 held-out object names, 23 held-out pairs. All leak checks clean.
- `scenespec/data/unsupported_v0.jsonl`: 11,083 labels read as pick and place but outside scope, with reasons.
- Pilot rebuilt (`pilot_v0.jsonl`). The old task 02 (stick from one pot to another) is now unsupported and was
  replaced by the sampler.

## 2026-12-01. Checker stages 1 to 3 with boxes, and the stage 5 fixtures (run locally, free)

Files: `scenespec/spec.py` (stage 1), `geometry.py` (stage 2), `compile.py` (compiler around `build_model`),
`simcheck.py` (stage 3), `checker.py`, tests in `scenespec/tests/`.

Command:

    SCENESPEC_MENAGERIE=~/Documents/rl-gym/third_party/mujoco_menagerie PYTHONPATH=.:$HOME/Documents/rl-gym/.venv-sim \
      ~/Documents/Kearney/argus-lite/.venv/bin/python -m pytest -q scenespec/tests

Result: 37 passed with MuJoCo 3.17.0. Without MuJoCo: 31 passed, 6 skipped, so stages 1 and 2 import no mujoco.

- Fixtures that fail as they should: huge target (stage 2), object already in the target (stages 2 and 3),
  disabled collisions, hidden weld, zero gravity and a falling object (stage 3), 13 malformed outputs (stage 1).
- The hidden-weld fixture caught a real hole: the first version of the guard compared a numpy integer with an
  enum and let the weld through. Fixed; the guard now also follows welds declared through sites.
- Stage 3 settles for 1.5 s with the arm held at a home pose. An honest box settles 2.1 mm (its spawn gap) and
  does not slide.
- Not built yet: stage 4 (the controller), cylinders and capsules, a measured reach region (the xy bounds are
  still a guess).

## 2026-12-01. Template baseline on the pilot (run locally, free)

Command:

    SCENESPEC_MENAGERIE=... PYTHONPATH=... python -m scenespec.run_pilot --tasks scenespec/data/pilot_v0.jsonl \
      --sizes scenespec/data/sizes_pilot_v0.json --method template --out scenespec/results/pilot_v0_template.json

The template (`scenespec/template.py`) uses rl-gym's ten nouns, a 6 cm default box, rl-gym's fixed 14 cm
container and 16 cm support, and fixed positions.

| Stage | Passed of 20 |
|---|---|
| 1, strict JSON and bounds | 20 |
| 2, geometry and plausibility | 3 |
| 3, compiles and settles (run on the 3) | 3 |

- By bucket: unseen object 1 of 8, unseen pair 0 of 4, seen 2 of 4, train 0 of 4.
- Stage 2 checks: object size plausible 7 yes, 9 no, 4 no reference. Target size plausible 7 yes, 12 no, 1 no
  reference. Object fits target 18 yes, 2 no. The other checks passed for all 20.
- The three passes: rubber duck toy in bowl, plushie on tray, ball on plate.
- How many pilot tasks can pass stage 2 at all (a grid search over the reference ranges, not saved as a script):
  14 can, 5 have no reference (toothbrush, pen, doll, lid, platform), 1 has a reference below the spec's 5 mm
  minimum size (a 2 mm craft stick).
- Reading: the default box does not pass the plausibility rule for most objects, so the template does not win
  as it stands. A lookup table of real sizes would do much better at stage 2; that stronger baseline is not
  built.
- Unverified: the pilot is not hand-checked. Stage 4 has not run on anything.

## 2026-12-01. Lookup baseline and the supported-task rule on the pilot (run locally, free)

Commands: `python -m scenespec.run_pilot --method template ...` and `--method lookup --table
scenespec/data/sizes_teacher_pilot_v0.json ...`, same tasks and checker references. Tests: 42 passed with MuJoCo.

- Unsupported, not scored (5 of 20): book (too wide for the gripper), craft stick (thinner than 5 mm),
  toothbrush and doll (no object reference), "silver platform" (no target reference).
- Template: 3 of 15. Seen object 2 of 7, unseen object 1 of 5, unseen pair 0 of 3.
- Lookup: 3 of 15. Seen object 2 of 7, unseen object 1 of 5, unseen pair 0 of 3. It passes different tasks from
  the template (straw in mug, duck in pot, duck toy in bowl).
- All 3 that pass stage 2 also pass stage 3, for both methods.
- **The expected gap did not show.** The lookup is no better on seen objects than the template. Reasons I can
  see in the results: its table covers 7 object names; several values are poor (the only plush found is 25 cm,
  the only block 8.9 cm); and it fails target plausibility on 5 tasks and object plausibility on 9. A lookup
  with a good table should do much better on seen objects. This run does not show that, and it does not show
  the opposite either.
- The template's start position moved from y = -0.12 to y = -0.20 so large targets do not overlap the object at
  the start. The template's pass count did not change.
- Unverified: 15 scored tasks is a small sample, and the pilot is still not hand-checked.

## 2026-12-01. Base Gemma on the pilot (one Modal H200, about 0.40 dollars by estimate)

- The 26B model loads on one H200: 52.9 GB peak. Load 38.6 s, generation 244.7 s. Run details in MODAL_LOG.md
  and GEMMA_LOG.md.
- Stages 1 and 2 on the 15 scored pilot tasks: greedy 2 pass, best of 5 samples 3 pass. Stage 1: 14 of 15.
- Base Gemma does not pass most of stage 2. Reading the failures against the references:
  - Real geometry failures (4): a pen, marker or straw laid flat does not fit a bowl or mug; a coffee cup does
    not fit a mug. Base Gemma never stands a long object on end.
  - Start positions overlapping the target (2).
  - Size failures where the reference is narrow and may be the one at fault: fork thickness 1 cm against a
    single product's 0.5 cm; a 4 to 5 cm building block against Lego-scale sources; sauce bottle and lid against
    one or two products; basket and pot sizes against few sources.
- So 2 of 15 understates base Gemma. The pilot references came from one or two sources per name; the
  three-source references are needed before this number means much.
- The pilot's go signal "base Gemma passes at least 2 of 20 and fails at least 5" holds on these numbers.

## 2026-12-01. Gripper rule on the full split with `sizes_v1` (draft references, machine-read)

Command: `python -m scenespec.sizes.build_reference --raw ../firecrawl_raw --queries
scenespec/data/size_queries_v1.json --tasks scenespec/data/droid_tasks_v0.jsonl --split scenespec/data/split_v0.json
--flags scenespec/data/sizes_v1_flags.json --out scenespec/data`.

| Object status | Names | Labels |
|---|---|---|
| supported | 52 | 3,234 |
| too wide for the gripper | 21 | 1,045 |
| no reference (not scraped, under 10 labels or no referent) | 203 | 604 |
| total | 276 | 4,883 |

- Of the 3,234 supported labels, 1,800 have an `ok` reference and 1,434 a `low_confidence` one.
- These counts are not reliable yet. Rows that look misread would move 832 labels from too wide to supported
  (marker 482, spoon 273, knife, bar, candy, car) and 74 from supported to too wide (bowl). The 472 "lid" labels
  are undecided: the sources mix small stoppers with pot lids.
- If those suspicions are right, supported labels are about 3,990 with small lids counted, or about 3,520 if lids
  are pot lids. That is an estimate from Claude's flags, to be settled by the hand review.
- The rule is not yet applied to the split file or the training set.

## 2026-12-01. Lid excluded; pilot rescored (run locally, free)

- Split rebuilt: 4,411 in-scope labels, 584 refused as `lid_needs_open_rim`. Buckets (labels): train 2,763;
  eval_unseen_object 780; eval_unseen_pair 310; eval_seen 267; excluded 191; eval_unseen_target 100. Leak checks
  clean.
- The pilot file is unchanged, so earlier model outputs still line up. Its lid task is now reported unsupported,
  leaving 14 scored tasks (6 seen object, 5 unseen object, 3 unseen pair).
- Rescored on 14: template 3, scraped-table lookup 3, base Gemma one try 2, base Gemma best of 5: 3.
- Stage 3 has now run on base Gemma's passing outputs: 2 of 2 (one try) and 3 of 3 (best of 5) settle.

## 2026-12-01. Teacher on the pilot, 200 training tasks, training-set lookup (OpenAI, 3.36 dollars in all)

- Model choice: a web search on 2026-12-01 says `gpt-6.2-astra` is OpenAI's flagship (8 / 40 dollars per million
  input / output tokens) and `gpt-6.2-sol` the cheaper model (2 / 10). Both are on the participant's key. Both
  were run on the pilot.
- Pilot, 14 scored tasks, stages 1 and 2: sol 8 on one try, astra 4. The cheaper model did better. On 14 tasks
  that gap is suggestive, not proven. Sol is the teacher for now.
- Go signal "teacher passes at least 12 of 20": not met as written (8 of 14 scored, 57 percent). The failures are
  all size plausibility against references built from one or two sources each.
- 200 training tasks (`scenespec/data/train_sample_v0.jsonl`): train-bucket labels whose object and target have a
  hand-reviewed pilot reference, spread over 10 object names. Sol, 5 answers each, 1,000 calls, 2.24 dollars.
- Verified through stages 1 to 3 (`python -m scenespec.build_training_set`): 380 of 1,000 answers pass; 88 of
  200 tasks keep an answer. Every answer that passes stage 2 also passes stage 3.
- Nothing was kept for pen and block, and one for bottle: pen and block answers fail the object size check
  (block references are Lego-scale; the pen reference is narrow) and bottle rests on a single product. Mug
  targets were never kept. The verified set is shaped by the references as much as by the teacher.
- Training-set lookup on the pilot (median verified values per name, default box for unseen names): 5 of 14.
  Seen object 4 of 6, unseen object 1 of 5, unseen pair 0 of 3. This is the gap the participant expected: the
  lookup works on names it has seen and not on the others.
- OpenAI spend: 0.26 + 0.86 + 2.24 = 3.36 dollars, from reported token usage, not from the dashboard.

## 2026-12-01. SFT smoke test passed; test set frozen

- Halo SFT with attention LoRA runs for Gemma 4 26B-A4B on one H200 at `expert_parallel_size: 1`. Halo accepted
  the config and a local JSONL dataset. Peak 55.9 GB, about 0.30 s per step at batch 4 once warm. Details in
  GEMMA_LOG.md and MODAL_LOG.md.
- Go signal "the 26B model loads on one H200": met for inference (52.9 GB) and for LoRA training (55.9 GB).
- `scenespec/data/test_v0.jsonl` frozen: 300 tasks. See DECISIONS.md.

## 2026-12-01. Rescore against the reviewed references, gripper rule on the full split (no API calls, free)

Full split (`python -m scenespec.tasks.apply_references`, output `scenespec/data/tasks_v1.jsonl` and
`tasks_v1_summary.json`), 4,411 in-scope labels:

| Status | Labels |
|---|---|
| supported | 3,353 (2,758 headline) |
| no object size reference | 593 |
| object too wide for the gripper | 236 |
| no target size reference | 174 |
| object excluded by the review | 55 |

- Train bucket: 2,093 supported (1,948 headline), 41 object names.
- Frozen test set: 190 of 300 supported: unseen object 59 (43 headline), unseen pair 81 (74), seen object 50 (42).
  65 test tasks lack an object reference (40 names) and 13 a target reference (11 names).
- Eval-bucket labels outside the test set that are supported: 847 (489 unseen object, 214 unseen pair, 144 seen).

Pilot, 16 scored tasks (4 unsupported: book too wide, stick excluded, platform has no reference, lid). Stage 3
ran on everything that passed stage 2 and all of it passed, so one column:

| Method | Passed of 16 | Seen object | Unseen object | Unseen pair | Headline only (of 12) |
|---|---|---|---|---|---|
| Template | 5 | 2 of 6 | 2 of 6 | 1 of 4 | 4 |
| Training-set lookup | 11 | 6 of 6 | 2 of 6 | 3 of 4 | 9 |
| Base Gemma, one try | 7 | 1 of 6 | 4 of 6 | 2 of 4 | 4 |
| Base Gemma, best of 5 | 9 | 3 of 6 | 4 of 6 | 2 of 4 | 5 |
| `gpt-6.2-sol`, one try | 12 | 4 of 6 | 5 of 6 | 3 of 4 | 8 |
| `gpt-6.2-sol`, best of 5 | 13 | 4 of 6 | 5 of 6 | 4 of 4 | 9 |
| `gpt-6.2-astra`, one try | 12 | 4 of 6 | 5 of 6 | 3 of 4 | 9 |
| `gpt-6.2-astra`, best of 5 | 12 | 4 of 6 | 5 of 6 | 3 of 4 | 9 |

- Results: `scenespec/results/pilot_v1refs_*.json`. Base Gemma stage 1: 15 of 16; all others 16.
- The teachers are level with each other; sol stays the teacher because it costs a quarter as much.
- Base Gemma moved from 2 to 7 on one try. The earlier score was held down by narrow references.
- The training-set lookup is 6 of 6 on seen objects and 2 of 6 on unseen objects. It also passes 3 of 4 unseen
  pairs, so a pair of known names is not hard for a lookup.
- The margin fine-tuning has to show is on unseen objects, where base Gemma is at 4 of 6 and the teacher at 5 of
  6. That is one task on a sample of six. The pilot is too small to say whether there is room.
- The 200 training tasks re-verified against the reviewed references (`scenespec/data/sft_smoke_v1*`): 751 of
  1,000 answers pass stages 1 to 3 and 163 of 200 tasks keep one. All ten object names now keep rows.

## 2026-12-02. Dev-set results in one paragraph

On 182 dev tasks, one try: base Gemma 36.8 percent, tuned Gemma 74.2, the teacher 73.6, the hybrid baseline 67.0.
On the 82 unseen-object tasks: base 35.4, tuned 68.3, hybrid 35.4, teacher 74.4. On seen objects the lookup wins
(97.5 against 77.5 for the tuned model). Full tables, intervals and failure causes are in GEMMA_LOG.md.

Unverified or weak:
- Stage 3 has still never failed anything that passed stage 2, and there is no stage 4. "Pass" means plausible
  sizes, fits, starts clear and settles. It does not yet mean the robot can do the task.
- Unseen-object tasks come from only 11 object names, so the interval understates the uncertainty across names.
- The references are reviewed estimates, not measurements, and the teacher's failures are almost all size.
- One seed, one training run. Costs are estimates from wall time and token counts, not dashboard readings.
- OpenAI spend so far: 28.43 dollars by token count (pilot 1.12, sample 2.24, dev 2.42, train 22.65).

## 2026-12-02. Few-shot baseline, stage 4, backups

- Few-shot base Gemma, one try: 68.1 percent on stages 1 to 3 and 66.5 at stage 4. Tuned Gemma: 74.2 and 66.5.
  On unseen objects few-shot is ahead (72.0 against 68.3). Best of 5 is level. Full table in GEMMA_LOG.md.
- Stage 4 exists and runs at about 0.3 s per episode. 19 of 20 hand-written scenes pass untuned. It cannot lift
  boxes about 12 mm thin or less; that removes pens and similar from every method that writes them.
- All saved dev answers and all 10,075 teacher training answers were rescored through stage 4 on Modal CPU in
  about 5 minutes of wall time.
- "lookup, else tuned" 81.9 percent (stage 4: 76.4); "lookup, else few-shot base" 83.5 (76.9); "lookup, else
  base" 67.0 (61.5).
- Adapter and training set backed up to private HuggingFace repos.
- Unverified: costs are estimates. The controller's thin-object limit has not been investigated. One training
  run, one seed, 11 unseen object names.

## 2026-12-02. Strict checker, v2 (summary; tables in GEMMA_LOG.md)

- Strict dev results, one try, stages 1 to 3: base 29.7, few-shot 64.8 (62.6 with strict examples), tuned v1 58.2,
  tuned v2 73.1, teacher 63.2, lookup 65.4. Unseen objects: base 30.5, few-shot 69.5 (63.4), v1 51.2, v2 53.7,
  teacher 63.4, lookup 30.5.
- v2 beats the prompt overall and beats its teacher, through seen names. On unseen object names the prompt and
  the teacher are still ahead.
- OpenAI: the re-ask cost 34.07 dollars by token count and stopped at its cap with 290 of 3,800 answers not
  asked. A first attempt crashed on a rate limit after about 90 seconds and saved nothing; its cost was not
  measured and could be a few dollars. The script now retries longer and never loses a run to one failed call.
  OpenAI spend so far: about 62.5 dollars by token count, plus that unmeasured attempt.
- Unverified: one training run per version and one seed; 11 unseen object names; references are reviewed
  estimates; costs are estimates.

## 2026-12-02. Morning round: diagnosis, rescore, eval command, test review

- Observed: v2's unseen-object gap sits in five names and is the object size copied or blended from a similar
  training name (fork gets the spoon's exact size). Details in GEMMA_LOG.md.
- Observed: the in-scope DROID labels have 200 object names in the train bucket. 55 have a size reference (40
  supported). The other 145 names cover only 339 labels: 3 names have 10 or more labels, 18 have 5 or more, 79
  have exactly one. Many are not single things (cylinder, fruit, tool, square, pack).
- Observed: with the blind test review, 229 of the 300 test tasks are scorable: seen object 56 of 80, unseen
  object 89 of 130, unseen pair 84 of 90. Without the reviewer_only names: 215 (54, 77, 84). Not scorable:
  27 excluded by review, 25 too wide for the gripper, 15 with no target reference, 4 balls.
- Unverified: the eval command has not run on a GPU; the widening plan is a proposal with estimated costs.
- External lists kept outside the repo in `~/Documents/Halo-Competition/external_lists/`: LVIS v1 categories from
  the detectron2 repository (SHA-256 2fd8d25a...fc6a) and the YCB object list from the YCB benchmarks site
  (SHA-256 45833160...f017). YCB dimensions come from Table II of arXiv:1502.03143, copied as printed into
  `scenespec/data/ycb_table2.json`; the YCB website returned an error.
- OpenAI spend so far, by token count: about 62.5 dollars before today, plus 1.74 dollars for the page reader
  today, so about 64.3 dollars, plus the unmeasured crashed re-ask attempt (a few dollars at most).
- The page reader is a second use of `openai: gpt-6.2-sol`. It writes no training row; it reads sizes for the
  reference review.
- OpenAI spend, corrected: the dashboard read 43.42 dollars at 11:30 CST on 2026-12-02; my earlier 64.3 was too
  high because cached input was counted at full price. Since that reading, by token count: the name-pool page
  reader 1.74 (it may fall partly before 11:30), the LVIS filter about 0.30, the LVIS page reader 1.41. Estimated
  total about 46.9 dollars. The dashboard is the truth.
- Organizers' update of 2026-12-02: merge the `competition` branch at db5cca3f and update `base_commit` if the
  reference benchmarks are used. Checked, not done: the merge would be clean (19 commits, 192 files, no
  conflict); AGENTS.md changes only a Muse note. It waits for the participant's word because it edits the manifest.
- OpenAI spend after the 11:30 reading of 43.42 dollars, by token count with cached input at a tenth: page readers
  and LVIS filter about 3.45, teacher on the new tasks 18.34 (no cached input), re-ask 6.25 (87 percent of its
  input was cached). Estimated total about 71.5 dollars. The dashboard is the truth.
- Observed, 2026-12-02 afternoon: v3 76.9 percent on the dev set (v2 73.1), 61.0 on unseen objects (v2 53.7,
  few-shot 70.7), 85.0 on seen objects (v2 90.0). On the second dev set v3 66.7, v2 62.7, few-shot 42.7.
- Unverified: one training run and one seed per version; every v3-against-v2 interval overlaps; the two dev sets
  disagree about whether the prompt or the tuned model is better on unseen names; 59 of the 75 second-dev tasks
  are swapped sentences.
- A Hugging Face token was given in the session on 2026-12-02. It is in `.env` only. The session log now holds
  four secrets that must be removed before the trajectories are submitted: the Firecrawl key, the earlier
  Hugging Face token, the OpenAI key and this token.
- OpenAI on the night of 2026-12-02, by token count: teacher on the second dev set 0.16, name-pool filter 3.68.
  Estimated total about 75.4 dollars. The dashboard is the truth.
- WordNet 3.1 (`wn3.1.dict.tar.gz` from wordnetcode.princeton.edu) and the Open Images boxable class list are kept
  outside the repo in `~/Documents/Halo-Competition/external_lists/`.
- OpenAI, later on the night of 2026-12-02, by token count: pool trim 0.28, teacher estimates for the pool 2.39.
  Estimated total about 78.1 dollars.
- The THINGS concept file and the OpenSubtitles frequency list are kept outside the repo in `external_lists/`.
- OpenAI, late on the night of 2026-12-02, by token count: teacher answers for the v5 rows 19.19, the re-ask
  7.35, the v6 sense question 0.26, teacher estimates for the v6 pool 2.50; 29.30 together. Estimated total about
  107.4 dollars. The dashboard is the truth.
- Hugging Face on 2026-12-03, early morning, by job seconds: generation of Gemma's own answers 16.21, three
  training and scoring jobs 7.93; 24.14 together. Estimated total about 40.8 dollars. No OpenAI, Modal or
  Firecrawl calls.

## 2026-12-03. Side analysis for the writeup: how near are the size misses? (report only)

The headline stays at zero tolerance. This table only describes the misses. The real checker was rerun on saved
dev answers with the object and target ranges widened by a tolerance on both sides
(`scenespec/analysis/compare_many.py --tolerances`, result in `scenespec/results/v6_dev.json`). On the 157
unseen-object tasks a "size miss" is an answer whose object size is not inside its range; an answer that fails
stage 1 counts as a miss. Cells: size misses on the 157 / passes on the 157 / passes on all 257.

| Model | 0 percent | 10 percent | 20 percent | 35 percent |
|---|---|---|---|---|
| v3u | 41 / 103 / 196 | 29 / 116 / 209 | 19 / 125 / 219 | 9 / 137 / 234 |
| v5 | 41 / 105 / 198 | 28 / 117 / 210 | 15 / 129 / 224 | 7 / 139 / 236 |
| Base Gemma, few-shot prompt | 25 / 90 / 152 | 16 / 98 / 160 | 16 / 100 / 166 | 13 / 110 / 181 |

- v3u has 41 size misses by the checker's count (the participant counted 39 by hand); 22 of the 41 are within
  20 percent of the range edge and 32 within 35 percent. For v5, 26 of 41 are within 20 percent.
- The few-shot prompt has fewer misses (25) and they are further out: 9 are within 20 percent.
- The tolerance also widens the target ranges, so the pass counts move for both reasons.

## 2026-12-03. Overlap audit: training sentences against dev, dev2 and test (text and names only)

`python -m scenespec.analysis.overlap_audit --out scenespec/results/overlap_audit_v0.json`. One entry per
training task (v3u 2,744 tasks, v6b 2,507). No model answer of an eval task is read and no set is changed.
"Exact": same sentence after lowercasing and collapsing spaces. "Name only": same sentence once the object phrase
is blanked on both sides. "Same triple": same object name, target name and relation as a training task.

Against the v3u training tasks:

| Set, bucket | Tasks | Exact | Name only | Same triple | None of the three |
|---|---|---|---|---|---|
| dev, seen object | 40 | 0 | 25 | 35 | 3 |
| dev, unseen object | 82 | 0 | 53 | 0 | 29 |
| dev, unseen pair | 60 | 0 | 35 | 0 | 25 |
| dev2, real sentence | 16 | 0 | 10 | 0 | 6 |
| dev2, swapped sentence | 59 | 0 | 56 | 0 | 3 |
| test, seen object | 80 | 0 | 51 | 42 | 17 |
| test, unseen object | 130 | 0 | 74 | 0 | 56 |
| test, unseen pair | 90 | 0 | 46 | 0 | 44 |

Against the v6b training tasks the pattern is the same: exact 0 everywhere; name only 23, 49, 34, 8, 52, 47, 70,
44 in the same row order; same triple 32 (dev seen) and 37 (test seen), 0 elsewhere.

- The seen-object bucket shares triples with training by design: it is the same object and target in another
  sentence.
- 30 of the 80 test tasks in the seen-object bucket, and 9 of the 90 in the unseen-pair bucket, have an object
  name with no row in v3u. Most are names the checker does not support as objects (bowl, box, plate, mug and
  others, too wide for the gripper or excluded); a few are supported names that have no training row (ball,
  potato, scoop, teaspoon, corn, nut, pear, sponge). The split was made on the day-one name list.

## 2026-12-03, night. Test run plan (nothing scored; waits for the participant's go)

Written by Claude Code on the participant's request. The frozen test set has 300 tasks; the fresh set has 69.
Every GPU job is one H200 on Hugging Face Jobs (5 dollars an hour), stock Halo image, token as a secret, outputs
to the private bucket, neutral job names. The staged checkout holds the test files for these jobs only. No model
output for a test task is printed in a log or a report; only counts are.

| # | Job | What it runs | Estimate |
|---|---|---|---|
| 1 | GPU `test-a` | From a fresh clone of the clean branch: the judged command as written, seeds 0, 1 and 2, with the adapter. Each run prints the adapter alone first and the self-splice last. About 730 s a run | 40 min, 3.30 dollars, timeout 55 min |
| 2 | GPU `test-b` | The same clone: the judged command without `--adapter` (base Gemma), seeds 0, 1 and 2. About 300 s a run | 18 min, 1.50 dollars, timeout 30 min |
| 3 | GPU `test-c` | `infer_plain` on the test set: base with few-shot prompt v0, base with few-shot prompt v1, tuned v2 (`Chidera123/scenespec-gemma4-26b-a4b-lora-v2`); then `eval --vote` with the adapter (the extra system result); then on the fresh set: base plain, both few-shot prompts, v2, and `eval --self_splice --vote` with the adapter | 45 min, 3.75 dollars, timeout 60 min |
| 4 | OpenAI | Teacher `gpt-6.2-sol`, one answer, plain prompt and few-shot prompt, 300 test and 69 fresh tasks (738 calls) | about 3 dollars, cap 5 |
| 5 | OpenAI | Frontier `gpt-6.2-astra` at xhigh, plain and few-shot v1, test and fresh. Scaled from dev: test 3.60 and 12.30 dollars, fresh 0.85 and 2.85 | about 19.60 dollars, cap 24 |
| 6 | CPU | Lookup table (`sft_v3u_lookup.json`) and the two hybrids (lookup if the name is in training, else base; else few-shot), from the answers of jobs 2 and 3 | 0 |
| 7 | CPU | Median splice as a labelled extra row, from the answers of jobs 1 and 3 | 0 |
| 8 | CPU | The two extra test views (`test_views_v0.json`: tasks with no name-only twin in training; tasks by number of training rows), for every method, from saved answers | 0 |
| 9 | CPU | Fresh set table (rare objects check) for every method, with `sizes_fresh_v0_reviewed.json` | 0 |

Totals: Hugging Face about 8.55 dollars over three jobs; OpenAI about 22.60 dollars.

Order: jobs 1 and 2 first. Their numbers fill `result.baseline`, `result.value` and `result.repeats` (3). Then jobs
3 to 9. Every score is taken once; a job that fails for an infrastructure reason before printing a score is rerun
and logged.

Open points for the participant before the go:
- If a v10 adapter is adopted, job 1 uses it and v3u moves to job 3.
- Jobs 1 and 2 need the clean branch to hold the final code; the checkpoint repo stays private until submission
  day, so the jobs pass the token. The judges' run has no token, so the repos must be public by then.
- The frontier few-shot run on the test set is the most expensive single item (12.30 dollars). It can be dropped.

## 2026-12-04: comparison page and video (local only)

- `scenespec/analysis/compare.py` builds `scenespec/media/compare_v0/` (git-ignored): `index.html` and `comparison.mp4`. Plain Gemma (`hf/o_base.json`) beside the official method (self-splice on v3u). CPU only, saved dev answers, nothing published.
- `scenespec/analysis/look.py` holds the cosmetic look: colours from colour words, brighter headlight, closer camera, sentence on each frame. It changes only render attributes on the model `build_scene` returns. Compiler and checker are untouched.
- Rescored on the 257 dev tasks: 75 and 207. Failed tasks by reason (plain, ours): not a valid scene 12, 3; object size 43, 29; target size 82, 10; does not fit 91, 9; starts in or on the target 25, 1; wrong kind of target 4, 0; simulator 0, 0.
- 12 rule tasks: SHA-256 of "compare_v0:<task id>", first 4 per bucket; plain passes 2, ours 11. Four hand-picked tasks are labelled as such; the video uses three of them.
- Folder size 12.5 MB, video 30.8 s. Test set and fresh set not read or scored.
- Second pass the same day, after the participant found the page unclear and asked why every object is a block: one side-by-side clip per task, a short "how to read this page" section, the video at the top, a legend of object and target on each frame, and render-only rounder shapes by object name (cylinder, ellipsoid, capsule drawn inside the same box). The scene format has one shape, a box, and the physics still uses it; the page says so.
- Third pass: the participant found the improvement hard to see. Added a pass/fail grid of all 257 tasks per model at the top, and on each task a gauge per size (real-world range as a band, each model's value as a mark; agrees with the checker on all 499 buildable answers) and a to-scale top view with rejected items outlined.

## 2026-12-04. Organizers' news and the upstream competition branch (fetched, not merged)

- News as given by the participant from Discord and its FAQ of December 3: the eight points are in DECISIONS.md
  (deadline December 13; several models allowed; general-ability check on instruction following, knowledge, math
  and tool use; one entry per team per track, a second track possible with the same method on another model; eval
  up to 2 hours; top five retrained from the training command; writeup on a Space or Lovable, prose by the
  participant; trajectories needed for the best overall prizes).
- `git fetch halo`: `halo/competition` is at `f872dce7`; our last merge is `db5cca3f`, which is also
  `base_commit` in the manifest. 113 files changed, 8,601 lines added, 535 removed.
  - `AGENTS.md`: one sentence added. Rows listed in `competition/relaxed_repeats.py` (four Muse rows) may be
    measured twice per side through that script. Nothing else changed.
  - `competition/submission.yaml` (the template): no change. Its comment still gives December 10 as the deadline.
  - `competition/relaxed_repeats.py`: new, for those four optimization rows only.
  - `README.md`: change notes of December 3 and 4. Each says no file the reference benchmarks hash changed and a
    merge is not required; a merge moves `base_commit` to the tip. Fixes are in offline and online GRPO dataset
    maps, the White Circle scorer (pacing, retries), VLM string content, the ReAct parser, tied-embedding LoRA
    saves, and Muse support on the branch.
  - Nothing in the diff touches the Gemma SFT LoRA path we train with, by the file list. Not merged.

## 2026-12-04. Pack for the RL work; gallery and result files in the dataset repo

- `scenespec/analysis/rl_pool.py` exports the rescored pool (the v9 candidates: every distinct parsable saved
  answer of the teacher and of base Gemma with a few-shot prompt for the 2,744 v3u training tasks, rescored on
  stages 1 to 3 against the references the rows were filtered with). `scenespec/results/rl_pool_v0.jsonl`: 29,942
  rows, 20,169 pass and 9,773 fail (teacher 13,242 / 6,284, Gemma few-shot 6,927 / 3,489), 58.8 MB, not in git,
  fetched with `python -m scenespec.large_files --fetch rl_pool`. Fields: id, prompt, answer, passed,
  first_failed_check, object_size_m, failed_checks, source, object_name, target_name. First failed check: target
  size 4,180, object size 4,052, fit 743, overlap at start 347, grasp width 259, out of bounds 175, wrong keys 15,
  target kind 2. Training tasks only; dev answers are not in it (Claude's choice).
- `project_logs/RL_HANDOFF.md`: the dev eval command with the self-splice, the file table, the rule for a new
  adapter, and the two design points.
- Decision 4: the gallery (`scenespec/media/gallery_v3u/`) and the result files that were not yet in the private
  dataset repo are uploaded and listed in `scenespec/large_files.json`. The other result files over 200 KB were
  already there.

## 2026-12-04. Track scouting (read from files; nothing run)

- `project_logs/TRACK_SCOUT.md`. Second post-training track: the cheapest two by estimate are Ministral 3 8B
  (about 3.20 dollars; only the 14B has a LoRA recipe, and whether Ministral counts for `ft-mistral` is to be
  confirmed) and Inkling-2-Mini (about 5.00 dollars; the only one-GPU LoRA recipe measured on an H200). Gemma
  optimization track: rows, categories, how gain is measured and what must stay identical are in the note, with
  three candidate changes. No optimization code is written.

## 2026-12-04. Held-out set v1: names drawn; references blocked by a rejected OpenAI key (nothing scored)

- Names (`scenespec/tasks/build_heldout_v1_names.py`, free): candidates are every entry of the v5 pool
  (`name_pool_v5_trimmed.json`, 970 that passed its object filter) and the v6 pool (`name_pool_v6.json`, 103 new
  with a yes on the one-hand question), 1,073 in all, whatever happened to them later. Removed 275: 86 training
  names of the vote's second adapter, 71 the task parser cannot read, 65 sharing a head word and 37 a WordNet
  synset with a v3u, sft_v6b, dev, dev2, test or fresh name, 16 fresh names. 798 remain; 200 drawn with seed
  20261204 (`scenespec/data/heldout_v1_names.json`; WordNet 186, THINGS 7, DROID 5, LVIS 2). Many are rare or
  vague words.
- References, evidence, targets, tasks, split and review file: scripts written
  (`scenespec/sizes/heldout_refs_v1.py`, `scenespec/tasks/build_heldout_v1.py`), not run. The OpenAI key in
  `.env` returns 401 `token_invalidated` on every call, including `/v1/models`. The 10-name pilot made no
  successful call. Spend: 0 dollars, 0 Firecrawl credits. The evidence step also needs the key (page reader).
- No model answered any held-out task and nothing was scored. The held-out files are never staged into a job
  (`NEVER_STAGED` in `scenespec/cloud/hf_job_eval.py`).

## 2026-12-04. Modal

- `modal billing summary`: metered cost this month 28.28 dollars, credits used 27.77, billed 0.00. The CLI shows
  no balance, so the 200 dollar credit is not confirmed from here. No Modal job is started until the participant
  reads the credit on the dashboard. This block's GPU work runs on Hugging Face Jobs.

## 2026-12-04. Held-out set v1 built (nothing scored; waits for the participant's review)

- References (`scenespec/sizes/heldout_refs_v1.py`): `gpt-6.2-astra` at xhigh, five separate calls per name, 1,000
  calls, 12.35 dollars (pilot of 10 names: 0.62). 187 of the 200 drawn names are kept by the agreement rule, 171
  with all five estimates agreeing. Dropped: beater, cam, connection, doubler, drug, finder, interface, lens,
  microfilm, resonator, shiv, torpedo, whizbang. No Gemma answer was used.
- Targets and tasks (`scenespec/tasks/build_heldout_v1.py`): 187 target-pick calls, 1.05 dollars. 748 tasks, four
  per name (two containers, two surfaces from the training target list, 18 targets used), every sentence read by
  the parser. 16 tasks do not fit by the proposed range and are flagged, not dropped.
- Split, seed 20261204: set A 93 names and 372 tasks, set B 93 names and 372 tasks; one name (quarrel) is in
  neither. Files `scenespec/data/heldout_v1_set_a.jsonl`, `_set_b.jsonl`, `_split.json`.
- Evidence (`scenespec/sizes/fresh_refs.py`, `scenespec/data/heldout_v1_evidence.json`): 154 of the 187 kept names
  searched, 33 not searched (credit cap). 52 names have at least one page stating three sizes (12 with three, 11
  with two, 29 with one), 48 more only a partial page, 54 nothing. 341 of 1,031 scraped pages were about a
  different thing: the search uses the bare name and rare words hit other senses. Page reader 1.88 dollars.
- Review file: `scenespec/data/heldout_v1_review.csv`, 200 rows: name, definition, the five ranges and reasons,
  the proposed range, gripper rule, the four sentences, evidence links, sizes and quotes, empty correction columns.
- Spend: OpenAI 15.27 dollars, Firecrawl 1,423 credits. No model answered a held-out task; nothing was scored.
- The references come from the frontier model, so its own score on this set is flattered.
- Claude's note: many drawn names are rare dictionary words, vague words, electronic parts, fish and fruit
  varieties, drug brand names, or adult and weapon items. The set does not look like the tabletop objects of the
  training and dev sets.

## 2026-12-04. Real shapes for pictures and clips (cosmetic; contact sheet waits for the participant)

- `scenespec/analysis/meshes.py`: a scene is built by the usual compiler and a mesh geom is added to the object's
  body afterwards. Looks mode (default when meshes are asked for): no contact, no mass, the box stays the collision
  shape and is hidden; the object pose after 600 steps equals the box scene's (difference 0.0 on one scene).
  Physical mode: the mesh hull collides, for demo clips only; it compiles and no clip was run with it. No scoring
  path imports the module. Off unless `look.Scene(..., mesh=...)` is passed; the comparison page is not changed.
- Table `scenespec/data/mesh_table_v0.json`: 15 of the 48 dev object names (80 of 257 tasks). YCB google_16k meshes
  for fork, spoon, knife, spatula, marker, scissors, screwdriver, apple, lemon, strawberry, bottle, can, cup, cube;
  Google Scanned Objects for tape. Both CC BY 4.0. Geometry only. Left out for want of a close match (Claude's
  choice): block, case, toy, doll, candy, crayon and every name with no scan.
- Scale: sorted mesh sides on sorted box sides, per axis; a scene keeps its box when one axis needs more than 1.5
  times the scale of another.
- Contact sheet `scenespec/media/mesh_sheet_v0.png` (12 dev scenes of the official method by a hash rule, one per
  object name): 4 with a mesh (strawberry, spoon, cube, marker), 7 with no close mesh, 1 kept as a box by the
  stretch rule (tape, 1.52).
- Rescore of the 257 dev tasks from saved answers: self-splice 207, donor vote 215, unchanged.

## 2026-12-04. If v11 seed 0 replaces v3u in the submission: what changes (nothing changed yet)

| Where | Now | With v11 seed 0 |
|---|---|---|
| Training command (`run.command` in the manifest) | `python -m scenespec.train_plain --data scenespec/data/sft_v3u.jsonl --name run-d ... --epochs 2` | the same with `--data scenespec/data/sft_v11.jsonl --tools_field tools --name run-aj --seed 0` |
| Recipe file `scenespec/configs/gemma4-26b-a4b-sft-lora.yaml` | dataset `sft_v3u`, no tools column | dataset `sft_v11`, `tools_field: tools` |
| Training data | `sft_v3u.jsonl`, 7,767 rows | `sft_v11.jsonl`, 8,729 rows, 15.0 MB, not in git: goes into the private dataset repo and `scenespec/large_files.json`. The 962 replay rows hold base Gemma's own answers (job `infer-ah`), so a retrain from the command needs this file as it is |
| Checkpoint repo root (`Chidera123/gemma4-26b-a4b-lora-main`) | the v3u adapter | the adapter in the bucket at `adapters/run-aj`; the v3u adapter can move to a subfolder |
| Training name list (`train_names_v3u.json`) | used by the self-splice | unchanged: v11 trains on the same scene rows |
| Manifest numbers on dev | 76.3 alone, 80.5 with the self-splice (196 and 207 of 257) | 75.5 and 79.4 (194 and 204 of 257); donor vote 213 against 215 |
| Manifest notes, limitations | regression numbers of v3u | the four-check table; the logged rule was missed by seed 1 on GSM8K |
| Training record, seconds, rows | `d_train.json` | `aj_train.json` (1,501.0 s, 8,729 rows) |
| Clean branch | built from v3u files | rebuilt once, with the replay builder, the general-check sets and scorer, and `sft_v11_summary.json` |
| Gallery clips | rendered from v3u scenes | re-rendered from the new adapter's scenes (CPU) |

- Not yet measured for v11 seed 0: a live run of the eval command (the scores above are from saved answers of the
  training job), stage 4, and the wording check.
- Cost estimate for one clean-branch rerun on Hugging Face: about 0.95 dollars with `--self_splice` (660 s for
  v3u), or about 3.45 dollars with `--donor_vote` as well (2,500 s). The uploads cost nothing.

## 2026-12-04. Held-out set v2 built: filter, refill, xAI size check (nothing scored)

- `scenespec/tasks/build_heldout_v2.py`. Filter: the question logged in DECISIONS.md, to `gpt-6.2-astra` (xhigh) and
  `grok-4.7` (default effort), with name and definition; yes only when both say yes.
- v1 names: 200 asked, 56 pass the question, 46 of them with a v1 reference and a supported range. 66 fail only on
  the rare-word condition and go to `scenespec/data/heldout_rare_v1.json` (unscored). 88 dropped
  (`heldout_v2_dropped.json`): 78 fail the question (37 with the gripper or solid-item condition false, 41 on
  other conditions only), 3 pass but have no agreeing v1 reference, 7 pass but are not a supported task by their
  range. xAI size check on the 46: 28 ok, 11 flagged, 5 dropped (bream, fondant, noisemaker, sparerib, teacake),
  2 with no agreeing xAI range (kept, flagged). 41 v1 names stay, 21 in set A and 20 in set B.
- Refill, most common first: 767 candidates reached (686 v5 pool, 81 v6 pool; LVIS and Open Images not needed).
  171 not asked (parser cannot read 51, head word 48, synset 41, rest "ends in" a blocked name), 596 asked of the
  OpenAI model, 231 of those of the xAI model. 391 fail the question, 6 no agreeing OpenAI reference, 13 not a
  supported task, 11 dropped by the xAI size check, 175 accepted. 159 used (115 ok, 39 flagged, 5 no xAI range), all
  from the v5 pool; 16 spare, in no set.
- Sets, seed 20261204: set A 100 names and 300 tasks, set B 100 names and 300 tasks, three tasks per name, every
  sentence read by the parser as a name outside the v3u list, every task fits by its range. 50 names carry the xAI
  flag and 7 have no xAI range. Files `scenespec/data/heldout_v2_set_a.jsonl`, `_set_b.jsonl`, `_split.json`,
  `_estimates.json`, `_filter.json`, `_names.json`; review file `heldout_v2_review.csv` (200 rows, flagged first).
- Claude's choices: the xAI model is asked the filter question for a refill candidate only after an OpenAI yes;
  "supported" is the scorer's own test (middle low at most 7.5 cm, smallest high at least 0.5 cm, largest low at
  most 30 cm); a name with no agreeing xAI range is kept and flagged; commonness is the OpenSubtitles rank the
  pool's frequency floor used; new names are assigned to the smaller set after a seeded shuffle; for new names
  four sentences are made as in v1 and the first three kept.
- Spend: OpenAI 18.87 dollars (2,006 calls), xAI 16.19 dollars (1,616 calls). No Firecrawl. No model answered a
  held-out task; nothing was scored.
- Known limit: the references come from two labs, so those labs' own rows on this set are flattered. Several
  accepted names are everyday words in a narrow sense (chess pieces, watch parts), and the sentence shows only the
  word. Both models also passed a few adult or hygiene items (dildo, vibrator, douche, tampon, nipple).
- Spend of the afternoon block: Hugging Face 3.12 dollars (the day 19.57 of the 20.50 cap), OpenAI 18.87 of 30,
  xAI 28.57 of 40 (leaderboard 12.38, held-out 16.19), Modal 0, Firecrawl 0.

## 2026-12-04, evening. Held-out v2 after the participant's hand review (nothing scored)

`scenespec/tasks/apply_heldout_v2_review.py`, rules in DECISIONS.md. 60 names dropped by the review; 140 kept; 32
with the participant's own ranges, 108 with the lower low end and higher high end of the OpenAI and xAI ranges (no
kept name is without an xAI range once the overrides are in). The supported test on the final ranges dropped no
name. After the drops set A had 72 names and set B 68; `shortcake` and `awl` moved from A to B (seed 20261204).
Final: set A 70 names and 210 tasks, set B 70 names and 210 tasks. Reference file for the scorer:
`scenespec/data/sizes_heldout_v2.json` (targets copied from the dev reference file). Known limits: the set leans
toward small food items; the references come from two labs plus the participant's hand review.

Names by the midpoint of the reference range of the longest side (`scenespec/results/heldout_v2_longest_side.json`):

| | Names | Median, cm | Under 5 cm | 5 to 10 cm | 10 to 20 cm | 20 cm and over |
|---|---|---|---|---|---|---|
| Set A | 70 | 7.3 | 20 | 27 | 18 | 5 |
| Set B | 70 | 8.0 | 22 | 23 | 17 | 8 |
| Dev unseen names | 26 | 11.1 | 2 | 9 | 14 | 1 |

## 2026-12-04, evening. Contact sheet v1 (cosmetic; waits for the participant; comparison page not changed)

- Textures: the YCB (google_16k `textured.obj` + `texture_map.png`) and Google Scanned Objects textures are now used.
  `scenespec/analysis/mesh_prepare.py` (needs trimesh, pillow, pymeshlab; not in the scoring environment) joins a
  source mesh into one mesh with one texture image, reduces it to about 20,000 faces when heavier (quadric edge
  collapse with texture), caps the texture at 1024 pixels, and writes OBJ + PNG. `meshes.py` reads them and adds the
  texture and a material through MjSpec; `look.Scene` leaves a textured mesh in its own colours. `mesh=` is still off
  by default; compiler, checker and scorer untouched.
- Third source: Objaverse 1.0, LVIS-labelled objects. Only CC BY objects were used (CC0 allowed, none picked).
  Candidates were first looked at as Sketchfab thumbnails (licence-filtered list), 43 files downloaded (56 MB), each
  prepared mesh rendered and looked at, 19 kept. uid, licence, author and page of each are in
  `scenespec/data/mesh_table_v1.json` (and in `meshes_v1/NOTICE.txt`); rejected picks with reasons are in the table
  under `rejected_after_thumbnail`.
- Table v1: 34 of the 48 dev object names (v0: 15): 14 YCB, 1 Google Scanned Objects, 19 Objaverse. 182 of 257 dev
  tasks have a name with a mesh. New: avocado, carrot, crayon, eggplant, eraser, egg, microphone, milk, pen, pencil,
  remote, cellar, soap, syringe, toothbrush, toothpaste, zucchini, bar, brush. Still boxes (14): battery, block,
  candy, case, chopstick, cutter, doll, glass, lighter, marshmallow, pod, sweet, teabag, toy.
- Sheet `scenespec/media/mesh_sheet_v1.png` (1.5 MB; 24 dev scenes of the official v3u self-splice answers by the hash
  rule 'mesh_sheet_v1:<task id>', one per object name). Per scene: box close up, mesh close up from the same camera,
  wide view. Close camera: looks at the object, distance set so the longest side is 0.5 of the picture width.
  15 of 24 show a mesh; 8 have no close mesh; 1 (spatula) stays a box by the stretch rule.
- Claude's choices: stretch limit raised from 1.5 to 2.0 (at 1.5 the sheet had 11 of 24; fork, zucchini, cellar and
  toothpaste were kept as boxes); "bar" (candy bar) uses a plain chocolate bar; "brush" uses a paint brush; "cellar"
  uses a salt shaker; block is left a box (a block is a box); doll, toy, candy and sweet left out (character models
  or branded packs); battery left out (scans with debris); glass left out (transparent material does not render).
  A textured mesh shows its own colours, so a colour word in the sentence ("black pen") may not match the mesh.
- Checks: looks-mode pose difference against the box scene 0.0; rescore of the 257 dev tasks from saved answers:
  v3u self-splice 207, donor vote 215; v11 seed 0 alone 194, self-splice 204, donor vote 213. All unchanged.
- Files outside git, uploaded to the private dataset repo (commit c4aa2593): `scenespec/media/meshes_v1/` (69 files,
  33 MB) and the sheet; listed in `scenespec/large_files.json`; `.gitignore` has both paths.
- Cost: 0. No GPU, no paid call.

## 2026-12-04, evening. Modal parity check: 203 against 204; set A not started

- The eval command with the self-splice, v11 seed 0, 257 dev tasks, on Modal: alone 194, self-splice 203. The
  expected 204 came from saved answers made by `scenespec.infer_plain` on Hugging Face.
- One task changed: `dev2_v0_toothpaste_00` (pass with the saved answers, fail in the Modal run). Its full-strength
  answer is the same; its strength 0.5 answer differs (object 6 x 3.5 x 18 cm against 3.5 x 3.5 x 18 cm), and the
  spliced scene takes that size. 9 final answers differ in all; only this one changes pass or fail.
- Cause, measured with a second job: the same script on Modal gives the same strength 0.5 answers as on Hugging
  Face for all 257 tasks, and 204. So the platform is not the cause of the missing task. The eval command runs
  the strength 0.5 pass on the 157 unseen-name tasks only, in batches of 8; the saved answers were made over all
  257 tasks in batches of 8. A task then sits in a batch with other tasks and other padding, and 15 of 157
  strength 0.5 answers come out different. The same thing is in the saved files for v3u, both made on Hugging
  Face: the live eval command and the script differ on 13 of 157 strength 0.5 answers (0 at full strength); there
  the count stayed 207 by chance.
- One platform difference exists: at full strength 1 of 257 answers differs between Modal and Hugging Face
  (`dev2_v0_zucchini_04`); pass or fail is unchanged (194 on both).
- So the eval command's own number for v11 seed 0 with the self-splice is 203 on Modal. The 204 and the 213
  recorded earlier are from saved answers and have not been produced by the eval command itself.
- Not done, waiting for the participant: the set A job, the seed 1 run, the frontier rows on set A, the rule, the
  move of the entry to v11 seed 0, the clean-branch rerun, and the new December 10 estimates.

## 2026-12-04, night. Sheet v1 fixes and meshes on the comparison page (cosmetic; scores unchanged)

- Colour rule (`meshes.build`, `TINT_DISTANCE = 0.35`): when the object phrase holds a colour word, the mesh's shown
  colour is measured as the mean of its texture read at the middle of every face, weighted by face area. If the
  RGB distance (0 to 1 a channel) to the named colour is over 0.35, the texture is left out and the mesh is drawn
  in the named colour. Otherwise the texture stays. On dev: the black pen, orange and white spoon, silver fork,
  red marker, blue cup and 16 more name and colour pairs are tinted; black remote, yellow lemon, white cellar,
  black spoon, black knife and orange bottle keep their texture.
- Cellar: the "Shaker" mesh (uid 5ba5959e, DownRev) is replaced by "Salt Shaker" by KatH10, CC BY 4.0, uid
  05308bf4da874a63b040399dca39489b (https://sketchfab.com/3d-models/05308bf4da874a63b040399dca39489b), 19,680
  faces, picked from the licence-filtered thumbnails of the LVIS categories saltshaker, shaker and pepper_mill and
  looked at in my own render. Two new table options, used for cellar only: `upright` (the mesh's longest axis goes
  on the box's vertical axis when the stretch rule allows it, otherwise the usual rank rule) and `end_to_end` (half
  a turn so the cap faces the camera when the shaker lies down). The old pick is listed under
  `rejected_after_thumbnail`.
- Sheet rebuilt: `scenespec/media/mesh_sheet_v1.png`, still 15 of 24 with a mesh; 34 of 48 dev names in the table.
- Comparison page: `scenespec/media/compare_v0/index.html` (local only, git-ignored, as before), rebuilt with
  `python -m scenespec.analysis.compare --out scenespec/media/compare_v0`. Every poster, the 16 clips and
  `comparison.mp4` are rendered again with `mesh="looks"`: the mesh is drawn, the box stays the collision shape. A
  scene with no fitting mesh keeps the rounder drawn shape or the box. The note under "How to read this" now
  starts "About the pictures: the physics and the score use the box." The legend swatch of a textured mesh shows
  the mesh's own colour. `index.json` (verdicts, arm outcomes, counts) is byte-for-byte equal in content to the
  one before the change.
- Not changed: the older gallery page `scenespec/media/gallery_v3u` (its four clips come from `media.clip`, a
  different picture path with no colours or meshes).
- Checks: rescore of the 257 dev tasks from saved answers: v3u self-splice 207, donor vote 215; v11 seed 0 saved
  answers 194, 204, 213. All unchanged. Looks-mode pose difference against the box scene after 600 steps: 0.0.
- Large files: new cellar mesh, NOTICE and the sheet uploaded to the private dataset repo; `large_files.json`
  updated (old cellar entries removed). The two old cellar files are still in the dataset repo (the delete command
  failed); nothing lists them.
- Cost: 0.

## 2026-12-04, night. Dev donor vote from the eval command; set A scored once

Dev, 257 tasks, v11 seed 0, the eval command with `--self_splice --donor_vote` on Modal (job `m_dev_dv`, 2,138.9 s):
alone 194, self-splice 203, donor vote 213. These replace the saved-answer numbers 204 and 213 in the tables.

Set A of held-out v2, 210 tasks, stages 1 to 3, references `sizes_heldout_v2.json`, scored once on the Mac from
answers saved on Modal (`scenespec/analysis/set_a.py`, result `scenespec/results/set_a_v0.json`). No task is
unsupported and no answer is missing. The thinking question finished on 207 of 210 tasks.

| Row | Passed of 210 | Size in range | Other checks pass |
|---|---|---|---|
| Gemma 4 26B, plain prompt | 59 | 107 | 110 |
| Gemma 4 26B, few-shot v0 | 109 | 145 | 157 |
| v11 seed 0 alone | 147 | 150 | 207 |
| v11 seed 0, self-splice | 147 | 149 | 207 |
| v11 seed 0, donor vote | 157 | 159 | 207 |
| v11 seed 1 alone (report only) | 126 | 129 | 207 |
| v11 seed 1, self-splice (report only) | 143 | 146 | 207 |
| v11 seed 1, donor vote (report only) | 151 | 154 | 207 |
| gpt-6.2-astra xhigh, plain prompt (flattered by the references) | 144 | 193 | 151 |
| gpt-6.2-astra xhigh, few-shot v1 (flattered by the references) | 158 | 205 | 163 |
| grok-4.7, plain prompt (flattered by the references) | 166 | 199 | 177 |
| grok-4.7, few-shot v1 (flattered by the references) | 179 | 192 | 195 |

Rule: donor vote 157 against self-splice 147, a lead of 10 with 5 needed: the donor vote is official. Final answers
differ on 198 of 210 tasks; pass or fail differs on 26 (18 only the donor vote passes, 8 only the self-splice).
Chain steps, self-splice: 204 spliced, 3 strength 0.5 answer as written, 3 plain answer kept; donor vote: 203
voted size, 6 strength 0.5 answer as written, 1 plain answer kept. The seed 1 donor vote uses the base-model
donors saved by the seed 0 job.

Paid calls for the frontier rows, by token count: OpenAI 2.19 + 8.48 = 10.67 dollars; xAI 4.10 + 3.24 = 7.34.

## 2026-12-04, night. The entry moved to v11 seed 0 with the donor vote (final_review stays false)

| Where | Before | Now |
|---|---|---|
| Eval command (`run.command`, `finetune.eval_command`) | `... --self_splice` | `... --self_splice --donor_vote` (prints alone, self-splice, donor vote; the last line is judged) |
| Training command | `--data scenespec/data/sft_v3u.jsonl --name run-d` | `--data scenespec/data/sft_v11.jsonl --tools_field tools --name run-aj ... --seed 0` |
| Recipe `scenespec/configs/gemma4-26b-a4b-sft-lora.yaml` | `sft_v3u.jsonl` | `sft_v11.jsonl`, `tools_field: tools` |
| Checkpoint repo (private) root | v3u adapter | v11 seed 0 adapter (`run-aj`, SHA-256 a1110cb5...); v3u adapter copied to `v3u/`; `aux/` untouched and unused |
| Training data | dataset repo of v3u | `scenespec/data/sft_v11.jsonl` in the private files repo, pinned in `scenespec/large_files.json` (15,374,093 bytes) |
| `finetune.dataset`, `dataset_code` | v3u repo, `build_training_set_v3.py` | the files repo, `build_training_set_v11.py` |
| `run.minutes` | 13 | 39 (estimate for the 300 test tasks, 169 with a name outside the training list) |
| `result.points` | 80.5, 76.3, 83.7 (v3u; saved-answer batches) | dev from the eval command: 82.9 donor vote, 79.0 self-splice, 75.5 alone, base 29.2; set A: 74.8, 70.0, 70.0, base 28.1. The `--vote` point is removed (not measured with v11) |
| `notes`, `limitations`, `builds_on`, `partner.used` | v3u and the self-splice | the donor vote, the set A rule, the four-check numbers of v11, the batch limit; three `builds_on` lines added (replay prompt sets, check sets, mesh sources) |
| `competition/SUBMISSION.md` | in step with the old manifest | in step with the new one |

## 2026-12-04, night. Clean-branch rerun and the December 10 plan on Modal (nothing scored on test, fresh or set B)

Clean branch `submission-rehearsal` rebuilt as one commit on `base_commit` (6ba3edb0, cut at work bee894fd; 222
tracked files left out: those in `large_files.json`, `scenespec/media/`, result files over 200 KB). Fresh clone,
Modal job `m_clean`, the judged command in its dev form with the adapter from the checkpoint repo: **alone 194,
self-splice 203, donor vote 213 of 257, 2,103 s** (load 37, answers 300, strength 0.5 pass 173, few-shot 290,
direct 8, thinking about 1,230, scoring and checks about 60). Same counts as the run from the work tree.

**Test run plan for December 10, on Modal** (replaces the Hugging Face plan of 2026-12-03 for the GPU jobs; the
CPU rows 6 to 9 of that plan stay). One H200 per job at about 0.00156 dollars a second as billed today. Estimates
scale today's dev and set A timings by task counts: test 300 tasks (169 names outside the training list), fresh 69
(all outside), set B 210 (all outside). Every job runs from a fresh clone of the clean branch with the eval command
itself; each score is taken once.

| # | Job | What it runs | Seconds | Dollars |
|---|---|---|---|---|
| 1 | `t1a`, `t1b`, `t1c` (side by side) | The judged command as written on the test set, seeds 0, 1 and 2: alone, self-splice, donor vote | 3 x 2,320 | 10.90 |
| 2 | `t2` | The judged command without `--adapter` (base Gemma) on the test set, seeds 0, 1 and 2 | 3 x 300 | 1.40 |
| 3 | `t3` | Set B: the eval command with the donor vote and with no adapter, references `sizes_heldout_v2.json` | 1,750 + 230 | 3.10 |
| 4 | `t4` | Fresh set: the same two runs, references `sizes_fresh_v0_reviewed.json` | 620 + 120 | 1.20 |
| 5 | `t5` | Few-shot v0 row on all test tasks (`infer_plain`), scored on the Mac | 350 | 0.55 |
| | Total | about 3.1 GPU hours; about 45 minutes of wall time with jobs 1 to 5 side by side | 11,200 | about 17.20 |

Optional paid rows, scaled from dev and set A: frontier on test, astra 3.60 + 12.30 and grok 7.00 + 3.80 dollars;
on set B, astra 10.70 and grok 7.35; on fresh, astra 3.70 and grok 2.45.

Open points for the participant:
- One run of the judged command on the test set is about 39 minutes with the adapter and about 5 without. Three
  seeds of both come to about 2 hours 15 minutes if the organizers run them one after another, against their
  stated limit of 2 hours. Greedy decoding gives the same answers for every seed.
- The checkpoint repo and the files repo are private; the judges' run needs them public by submission day.
- Not measured for v11 seed 0: stage 4 and the wording check.

## 2026-12-04, night. Second-model trial (Ministral 3 8B): stopped by the time box, no number

- Files, all new, no Gemma file touched: `scenespec/trial/ministral3-8b-sft-lora.yaml` (from the 14B LoRA recipe:
  r 64, alpha 128, attention q, k, v, o of the language model by regex, learning rate 1e-4 cosine, batch 4,
  2 epochs, `[/INST]` as the completion marker, max length 2,048 because the hub template adds a system prompt),
  `train_second.py`, `answers_second.py` (base plain, base few-shot v0, adapter at 1.0 and at 0.5, and a check
  that scaling changes the logits), `modal_trial.py`.
- The model is not gated. Two smoke jobs on one H100 failed within a second each, before the model was touched:
  whitehalo staged its config on a read-only Modal mount because `HALO_SCRATCH` was not set. The fix is one
  environment variable and has not been run: the time box (two failed GPU attempts) stopped the trial.
- The four dev numbers, the training time and the strength check do not exist. Cost: under 0.25 dollars.

Money, night block: Modal about 10.10 dollars (dev donor vote, set A, set A seed 1: 7.20; clean rerun 3.27; the
rest container starts and the two failed trial jobs), balance about 190.26. OpenAI 10.67 dollars and xAI 7.34 by
token count (frontier rows on set A). Hugging Face 0.

## 2026-12-05. Donors one by one, from saved answers (`scenespec/results/donor_report_v0.json`)

No GPU, no paid call. Dev is the eval command's own run (`m_dev_dv.json`), set A the saved-answer job
(`m_a_s0.json`). Reproduction check: dev 194 alone and 213 with the vote, set A 147 and 157. Information only.

**Object size in range, each donor alone**

| Donor | dev unseen (157): finished | in range | set A (210): finished | in range |
|---|---|---|---|---|
| adapter at 1.0 | 154 | 116 | 210 | 150 |
| adapter at 0.5 | 155 | 130 | 210 | 148 |
| few-shot | 156 | 133 | 210 | 145 |
| direct question | 156 | 116 | 210 | 153 |
| thinking question | 154 | 134 | 207 | 162 |
| median of the four | 157 | 141 | 210 | 161 |

| | dev (157) | set A (210) |
|---|---|---|
| At least one of the five donors in range | 154 | 201 |
| At least one of the four voting donors in range | 151 | 197 |
| Voting donors in range: 0 / 1 / 2 / 3 / 4 | 6 / 5 / 18 / 40 / 88 | 13 / 24 / 28 / 52 / 93 |

**Direction of size errors.** Out = answers out of range. s/b = too small / too big. Ratio = median distance past
the nearest range end.

| Donor | Set | Out | Some extent small | Some extent big | Smallest s/b | Middle s/b | Largest s/b | Ratio small | Ratio big |
|---|---|---|---|---|---|---|---|---|---|
| adapter 1.0 | dev | 38 | 18 | 21 | 2/7 | 5/15 | 16/6 | 1.11 | 1.27 |
| adapter 0.5 | dev | 25 | 9 | 17 | 0/0 | 1/10 | 8/7 | 1.50 | 1.17 |
| few-shot | dev | 23 | 11 | 13 | 1/7 | 4/1 | 7/6 | 1.65 | 1.12 |
| direct | dev | 40 | 26 | 17 | 13/9 | 15/5 | 7/8 | 1.30 | 1.11 |
| thinking | dev | 20 | 11 | 11 | 5/9 | 4/10 | 6/2 | 1.30 | 1.11 |
| median of four | dev | 16 | 8 | 10 | 1/4 | 2/1 | 5/6 | 1.54 | 1.15 |
| adapter 1.0 | set A | 60 | 11 | 49 | 4/30 | 4/25 | 8/24 | 1.14 | 1.20 |
| adapter 0.5 | set A | 62 | 16 | 46 | 8/31 | 9/18 | 8/25 | 1.33 | 1.25 |
| few-shot | set A | 65 | 13 | 55 | 2/43 | 3/21 | 8/15 | 1.20 | 1.25 |
| direct | set A | 57 | 36 | 24 | 9/18 | 21/3 | 21/6 | 1.33 | 1.33 |
| thinking | set A | 45 | 36 | 9 | 21/9 | 9/0 | 15/3 | 1.20 | 1.25 |
| median of four | set A | 49 | 16 | 34 | 7/24 | 6/8 | 9/12 | 1.18 | 1.15 |

By the real size of the object (midpoint of the reference range of the longest side). Each cell: out of range /
tasks, then too small / too big.

| Donor | Set | Under 5 cm | 5 to 10 | 10 to 20 | Over 20 |
|---|---|---|---|---|---|
| adapter 1.0 | dev | 0/10 | 16/57, 11/6 | 16/83, 7/9 | 6/7, 0/6 |
| adapter 0.5 | dev | 0/10 | 9/57, 3/7 | 16/83, 6/10 | 0/7 |
| few-shot | dev | 3/10, 3/0 | 10/57, 1/10 | 10/83, 7/3 | 0/7 |
| direct | dev | 2/10, 2/0 | 21/57, 12/10 | 17/83, 12/7 | 0/7 |
| thinking | dev | 1/10, 1/0 | 7/57, 3/5 | 12/83, 7/6 | 0/7 |
| median of four | dev | 1/10, 1/0 | 10/57, 2/9 | 5/83, 5/1 | 0/7 |
| adapter 1.0 | set A | 22/60, 0/22 | 28/81, 7/21 | 6/54, 0/6 | 4/15, 4/0 |
| adapter 0.5 | set A | 21/60, 3/18 | 21/81, 6/15 | 14/54, 1/13 | 6/15, 6/0 |
| few-shot | set A | 19/60, 0/19 | 21/81, 3/18 | 19/54, 4/16 | 6/15, 6/2 |
| direct | set A | 12/60, 3/9 | 21/81, 18/3 | 21/54, 12/12 | 3/15, 3/0 |
| thinking | set A | 9/60, 6/3 | 18/81, 15/3 | 15/54, 12/3 | 3/15, 3/0 |
| median of four | set A | 12/60, 0/12 | 17/81, 4/13 | 14/54, 6/9 | 6/15, 6/0 |

**The vote over every subset of the four donors.** Passed: stages 1 to 3, same splice, check and chain. Size: the
voted size in range. Minutes: one test-size run (300 tasks, 169 unseen names); a range runs from the set A thinking
rate (3.76 s a task) to the dev thinking rate (8.0 s a task).

| Voters | dev passed /257 | dev size /157 | set A passed /210 | set A size /210 | Minutes |
|---|---|---|---|---|---|
| adapter alone (no vote) | 194 | | 147 | | |
| few-shot | 206 | 133 | 142 | 145 | 16.2 |
| 0.5 (the self-splice) | 203 | 130 | 147 | 148 | 11.0 |
| direct | 199 | 116 | 150 | 153 | 11.1 |
| thinking | 215 | 134 | 161 | 162 | 21.6 to 33.5 |
| few-shot + 0.5 | 199 | 128 | 138 | 140 | 16.2 |
| few-shot + direct | 201 | 130 | 144 | 148 | 16.3 |
| few-shot + thinking | 208 | 133 | 150 | 157 | 26.8 to 38.7 |
| 0.5 + direct | 192 | 118 | 138 | 141 | 11.1 |
| 0.5 + thinking | 207 | 133 | 145 | 147 | 21.6 to 33.5 |
| direct + thinking | 209 | 135 | 144 | 147 | 21.7 to 33.6 |
| few-shot + 0.5 + direct | 214 | 145 | 156 | 158 | 16.3 |
| few-shot + 0.5 + thinking | 216 | 145 | 162 | 165 | 26.8 to 38.7 |
| few-shot + direct + thinking | 211 | 138 | 165 | 169 | 26.9 to 38.9 |
| 0.5 + direct + thinking | 209 | 137 | 169 | 174 | 21.7 to 33.6 |
| all four (official) | 213 | 141 | 157 | 161 | 26.9 to 38.9 |

**Thinking only when the fast donors disagree** (fixed in DECISIONS.md before it was computed)

| | dev | set A |
|---|---|---|
| Tasks where thinking is needed | 42 of 157 | 95 of 210 |
| Thinking finished where needed | 39 | 92 |
| Passed | 213 of 257 | 154 of 210 |
| Voted size in range | 144 | 158 |
| Minutes, one test-size run | 22.0 to 28.9 | |

**Time split of one test-size run of the judged command** (scaled from the dev run)

| Step | Seconds |
|---|---|
| Load | 39 |
| Adapter answers (300 tasks) | 351 |
| 0.5 pass (169 tasks) | 186 |
| Few-shot | 313 |
| Direct question | 8 |
| Thinking question | 1,352 |
| Scoring and checks | 70 |
| MuJoCo bootstrap and start | 12 |
| Total | 2,331 (38.9 minutes) |

The thinking step ran at 8.0 s a task on dev (251 s per batch of 32) and at 3.76 s a task on set A (113 s per
batch); with the set A rate the total is 26.9 minutes. Inside 25 minutes: every subset without the thinking donor
(11.0 to 16.3 minutes). Not safely inside: every subset with it.

## 2026-12-05. Size table v1 and the neighbors donor (`scenespec/results/five_donor_v0.json`)

| Size table v1 | Names |
|---|---|
| Candidate phrases after the exclusions | 15,989 |
| Removed by the exclusions (an eval name 1,665; shares a head word 934; shares a WordNet synset 710) | 3,309 |
| Eval names blocked (dev 11, dev2 15, test 64, set A 70, set B 70, fresh 40; training names excepted) | 259 |
| Passed the one-hand question (grok-4.7) | 8,595 |
| astra and grok ranges overlap on all three extents | 7,629 |
| Ranges do not overlap on some extent | 910 |
| No readable range from one of the two | 56 |
| v3u training names, with training sizes | 146 |
| Table | 7,775 |

| Object size in range, alone | dev unseen (157) | set A (210) |
|---|---|---|
| Neighbors donor (base Gemma, 8 neighbors in the prompt) | 116 | 144 |
| Direct question, for comparison | 116 | 153 |
| Reference row: median of the 8 neighbors, no model | 28 | 15 |

| Rule | set A /210 | dev /257 |
|---|---|---|
| Donor vote (official) | 157 | 213 |
| Five donor vote | 166 | 211 |
| Needed | 165 | 213 |
| Outcome | met | **not met: the entry does not change** |

Subsets with the neighbors donor, information only (passed, stages 1 to 3):

| Voters | set A /210 | dev /257 |
|---|---|---|
| neighbors | 144 | 196 |
| few-shot + neighbors | 140 | 189 |
| 0.5 + neighbors | 152 | 194 |
| direct + neighbors | 140 | 194 |
| thinking + neighbors | 142 | 201 |
| few-shot + 0.5 + neighbors | 160 | 212 |
| few-shot + direct + neighbors | 164 | 210 |
| few-shot + thinking + neighbors | 165 | 212 |
| 0.5 + direct + neighbors | 166 | 206 |
| 0.5 + thinking + neighbors | 164 | 208 |
| direct + thinking + neighbors | 169 | 209 |
| few-shot + 0.5 + direct + neighbors | 162 | 210 |
| few-shot + 0.5 + thinking + neighbors | 161 | 211 |
| few-shot + direct + thinking + neighbors | 160 | 210 |
| 0.5 + direct + thinking + neighbors | 157 | 207 |
| all five | 166 | 211 |
| reference row spliced in, no model | 96 | 139 |

Neighbors job on Modal (`m_near`, 120.5 s): embedding the table and the task phrases on CPU 19 to 21 s, model load
16 to 28 s, answers 14 s for 157 tasks and 12 s for 210. The live stock image has no `vllm` and no `sglang`
package (import check in the same job); torch 2.11.0, transformers 5.24.1.

## 2026-12-05. Second-model trial: Ministral 3 8B (`scenespec/results/trial_second_v0.json`). Trial only

Model `mistralai/Ministral-3-8B-Instruct-2512-BF16`, LoRA r 64, alpha 128 on q, k, v, o of the language model,
lr 1e-4 cosine, batch 4, 2 epochs, seed 0, the 7,767 v3u scene rows. One H100 on Modal. Greedy answers, the eval
command's prompts and checker, stages 1 to 3, the 257 pooled dev tasks.

| Row | Passed /257 | Unseen names passed /157 | Size in range /157 | Other checks pass /157 |
|---|---|---|---|---|
| Base, plain prompt | 0 | 0 | 0 | 0 |
| Base, few-shot v0 | 0 | 0 | 0 | 0 |
| Tuned alone | 159 | 65 | 71 | 145 |
| Tuned, self-splice at 0.5 | 171 | 77 | 83 | 144 |
| Base, plain prompt, code fence removed (information) | 24 | 14 | 52 | 28 |
| Base, few-shot v0, code fence removed (information) | 55 | 28 | 64 | 75 |
| Gemma 4 26B v11 seed 0 alone, for comparison | 194 | | | |
| Gemma 4 26B v11 seed 0, self-splice, for comparison | 203 | | | |

The base model wraps every answer in a code fence, which the strict JSON stage rejects.

| | |
|---|---|
| Training time | 2,195 s (36.6 minutes), 3,884 steps, 57.9 M trainable parameters |
| Answers | base plain 135 s, base few-shot 248 s, tuned 154 s, tuned at 0.5 (157 tasks) 96 s |
| GPU memory peak at inference | 21.7 GB |
| Strength 0.5 | 136 LoRA layers scaled; 149 of 157 answers at 0.5 differ from those at 1.0; logits restored exactly afterwards |
| Cost | smoke 260 s and full job 2,847 s on one H100: about 3.70 dollars |

## 2026-12-06. Contamination report, records, writeup table, repo scan (no GPU, no scoring)

**Our own contamination report** (`scenespec/analysis/contamination.py`, `scenespec/results/contamination_v0.json`). Sentences and names only.
Columns: exact = equals a training sentence; near = see the definition under the table; object swapped = equals a
training sentence once each side's object phrase is masked; both swapped = object and target masked (information only).

Training set sft_v11.jsonl: rows 8729, scene rows 7767, replay rows 962, distinct sentences 2744, distinct sentences object masked 885, distinct sentences both masked 194, training names 146.

| Set | tasks | distinct sentences | exact | near | object swapped | both swapped | object names | object names in training | tasks with training name |
|---|---|---|---|---|---|---|---|---|---|
| dev | 182 | 182 | 0 | 19 | 113 | 170 | 33 | 22 | 100 |
| dev2 | 75 | 75 | 0 | 6 | 66 | 75 | 15 | 0 | 0 |
| test | 300 | 300 | 0 | 32 | 171 | 284 | 88 | 24 | 131 |
| test: eval_seen | 80 | 80 | 0 | 25 | 51 | 75 | 42 | 21 | 50 |
| test: eval_unseen_object | 130 | 130 | 0 | 4 | 74 | 124 | 38 | 0 | 0 |
| test: eval_unseen_pair | 90 | 90 | 0 | 3 | 46 | 85 | 18 | 13 | 81 |
| fresh | 69 | 69 | 0 | 10 | 41 | 50 | 23 | 0 | 0 |
| set A | 210 | 210 | 0 | 55 | 200 | 207 | 70 | 0 | 0 |
| set B | 210 | 210 | 0 | 41 | 199 | 207 | 70 | 0 | 0 |
| generated 1,000 (seed 20261206) | 1000 | 1000 | 0 | 0 | 0 | 80 | 375 | 146 | 500 |
| generated 1,000 (seed 20261206): eval_seen | 500 | 500 | 0 | 0 | 0 | 39 | 146 | 146 | 500 |
| generated 1,000 (seed 20261206): eval_unseen_object | 500 | 500 | 0 | 0 | 0 | 41 | 229 | 0 | 0 |

Near duplicate: not an exact match, and the word-set Jaccard similarity with a training sentence is 0.8 or more, on sentences in lower case with punctuation removed.

**One table for the writeup** (`scenespec/results/writeup_table_v0.json`).

| Row | dev passed /257 | dev object size in range /257 | set A passed /210 | set A object size in range /210 |
|---|---|---|---|---|
| Ours: v11 seed 0 with the donor vote (official entry) | 213 | 233 | 157 | 159 |
| grok-4.7, few-shot v1 | 210 | 233 | 179 | 192 |
| gpt-6.2-astra xhigh, few-shot v1 | 192 | 239 | 158 | 205 |

Dev size ranges come from web evidence and the participant's review; set A size ranges come from the OpenAI and xAI models and the participant's review.

Object size in range: over all tasks of the set, the answer passes stage 1 and the object size check of stage 2.

**Platform usage through December 5** (`scenespec/results/platform_usage_v0.json`; December 6 is added at the end of the block).

| Platform | What ran there | Hours, tokens or credits | Dollars | Code that calls it |
|---|---|---|---|---|
| Modal | Gemma inference for scoring and for proposing training rows; fine-tuning runs v1 to v4; the eval command on dev, the saved answers for set A, reruns from a clean clone; the neighbors donor answers; the Ministral 3 8B trial (training and answers); parallel checker runs on CPU. | 7.68 H200 hours, 0.96 H100 hours, 26.5 CPU core-hours (billing report) | 44.01, all from credit (billing report) | `scenespec/cloud/modal_job.py`, `scenespec/cloud/gemma_infer.py`, `scenespec/cloud/gemma_sft.py`, `scenespec/cloud/eval_gpu.py`, `scenespec/cloud/check_cpu.py`, `scenespec/cloud/render_check.py`, `scenespec/cloud/bootstrap_check.py`, `scenespec/cloud/hf_backup.py`, `scenespec/trial/modal_trial.py` |
| Hugging Face | Hugging Face Jobs on one H200 (December 2 to 4): training runs (among them both seeds of the submitted recipe v11), the eval command, saved answers and the general-ability checks. Private Hub repos for the adapter and the training files, a private bucket for job outputs, and a mirror of the MuJoCo files the eval command fetches. | 47 jobs, about 20.7 H200 hours (estimate from running seconds) | about 103.7 (estimate, not the billing page) | `scenespec/cloud/hf_job_eval.py`, `scenespec/cloud/hf_job_smoke.py`, `scenespec/cloud/hf_backup.py`, `scenespec/bootstrap.py`, `scenespec/large_files.py` |
| Firecrawl | Web search with page text and page scrapes for real object sizes: the size ranges of the pilot, dev, test and training names, the web size pilot, evidence for the 40 fresh names, the hand-check sample of the v10 labels, and evidence for held-out set v1. | 8,997 credits (11,000 to 2,003) | not recorded (plan credits) | `scenespec/sizes/scrape.py`, `scenespec/sizes/build_reference.py`, `scenespec/sizes/build_test_review.py`, `scenespec/sizes/web_table_pilot.py`, `scenespec/sizes/fresh_refs.py`, `scenespec/sizes/read_pages.py`, `scenespec/sizes/extract.py` |
| OpenAI | gpt-6.2-sol as the teacher that proposes training rows, as page reader for size evidence and as grader; gpt-6.2-astra for size ranges of the held-out sets and the size table, and for the frontier leaderboard rows. | tokens not totaled | about 219.76 (one dashboard reading, then token counts and the ledger) | `scenespec/teacher/openai_teacher.py`, `scenespec/teacher/frontier.py`, `scenespec/teacher/paid.py`, `scenespec/sizes/read_pages.py`, `scenespec/sizes/web_vocab.py`, `scenespec/sizes/web_table_pilot.py`, `scenespec/sizes/label_names_v10.py`, `scenespec/sizes/heldout_refs_v1.py`, `scenespec/tasks/build_heldout_v2.py`, `scenespec/tasks/build_size_table.py`, `scenespec/analysis/regression_check.py` |
| xAI | grok-4.7 as the second lab for the size ranges of held-out set v2 and the size table (filter and sizes), and for the frontier leaderboard rows. | tokens not totaled | 52.95 plus at most about 0.80 | `scenespec/teacher/frontier.py`, `scenespec/teacher/paid.py`, `scenespec/tasks/build_heldout_v2.py`, `scenespec/tasks/apply_heldout_v2_review.py`, `scenespec/tasks/build_size_table.py` |
| Nebius | not used yet | not used yet | 0 | none |

Covers work through 2026-12-05. Per-block entries are in `scenespec/results/platform_usage_v0.json`.

**Card drafts** (not published): `competition/MODEL_CARD.md`, `competition/DATASET_CARD.md` (final since 2026-12-09; were the drafts).

**Trajectories, prepared only** (`scenespec/tools/prepare_trajectories.py`, `scenespec/results/trajectories_prepare_v0.json`; nothing uploaded).

| | |
|---|---|
| Files copied | 49 (69.7 MB) |
| Redactions | 96: 37 known keys by exact value, 11 older OpenAI keys by pattern, 48 email addresses |
| Second scan | 0 left |
| Archive | 24.68 MB (over 10 MB: it goes to a Hugging Face repo, not into git) |
| trufflehog | not installed; a second regex pass and an entropy check ran instead |

The live log is still being written: the script runs again on submission day.

**Scan of the clean branch** (`scenespec/tools/scan_repo.py`, `scenespec/results/repo_scan_v0.json`): `submission-rehearsal` at 621b63f7,
one commit on `base_commit`, 506 files added or changed over it. Keys and tokens: 0. Files over 10 MB: 0 (largest 2.72 MB).
Email addresses: 4, all placeholders inside public replay prompts (`replay_prompts_v11.jsonl`: boss@company.com,
john_doe@gmail.com, john.doe@gmail.com, johndoe@example.com). The work branch itself tracks five files over 10 MB
(`sft_v3u`, `sft_v5`, `sft_v6a`, `sft_v6b`, `sft_v7`); the clean branch leaves them out (`scenespec/tools/build_clean_branch.py`).

## 2026-12-06. Retrain rehearsal and the 1,000 generated items (Modal, scored once)

| Dev, 257 tasks, from the eval command | Alone | Self-splice | Donor vote |
|---|---|---|---|
| Submitted adapter (v11 seed 0) | 194 | 203 | 213 |
| Retrained from the clean branch, seed 0 (`m_re`, training 1,453 s) | 195 | 203 | 212 |

Answers identical to the submitted adapter's: full strength 85 of 257, strength 0.5 35 of 157, few-shot 157 of
157, direct 157 of 157, thinking 157 of 157.

Generator: `python -m scenespec.make_items --n 1000 --seed 20261206 --out items.jsonl --sizes_out items_sizes.json`,
then `python -m scenespec.eval --data items.jsonl --sizes items_sizes.json --seed 0 --bootstrap_mujoco [--adapter ...]`.
Names a bucket can draw from: unseen 229 (3,679 with `--any_list`), seen 146.

| Why a common-list name is not in the unseen pool (738 names) | Names |
|---|---|
| In the pool | 229 |
| Too wide for the gripper by its range | 324 |
| Head noun is a training name | 64 |
| Parser: deformable object | 49 |
| Thinner than the spec minimum | 40 |
| Parser: plural object | 25 |
| Parser: other; excluded by review | 7 |

| 1,000 generated items, seed 20261206, passed | All /1,000 | Seen /500 | Unseen /500 | Seconds |
|---|---|---|---|---|
| Base Gemma | 168 | 120 | 48 | 813 |
| Adapter alone | 634 | 439 | 195 | |
| Self-splice | 647 | 439 | 208 | |
| Donor vote (official entry) | 653 | 439 | 214 | 8,235 |
| Three fast donors (`--fast_donors`, same saved answers, information) | 654 | 439 | 215 | about 2,401 |

Time of the donor vote run: load 41, adapter answers 891, strength 0.5 pass 459, few-shot 807, direct 22,
thinking 5,834 (11.7 s per unseen task), scoring and checks 177.

## 2026-12-06. Scenes at scale (v11 seed 0, three fast donors for names outside the training list)

| Tasks | Count |
|---|---|
| In-scope DROID task labels (no sentence of test, fresh, set A, set B) | 4,012 |
| Generated items for new objects (seed 20261207) | 1,988 |
| Total | 6,000 |
| Object name not in the training list | 3,256 |
| Distinct object names | 2,229 |

| Check | Passed | Share |
|---|---|---|
| Stage 1: strict JSON and bounds | 5,967 of 6,000 | 99.5 |
| Stage 2 checks that need no size reference | 5,826 of 6,000 | 97.1 |
| Stage 3: compiles and settles in MuJoCo | 5,957 of 6,000 | 99.3 |
| Verified: all three | 5,826 of 6,000 | 97.1 |
| Stage 4: the fixed controller does the task | 5,383 of 5,482 judged | 98.2 |

| By source | Scenes | Verified | Stage 4 passed / judged |
|---|---|---|---|
| DROID task labels | 4,012 | 3,907 | 3,556 / 3,563 |
| Generated, new objects | 1,988 | 1,919 | 1,827 / 1,919 |

| Cost | |
|---|---|
| GPU | 2.60 H200 hours (three jobs, 9,349 s) |
| Dollars | about 14.20 (13.80 GPU, about 0.40 CPU) |
| Dollars per verified scene | about 0.0024 |

Stage 4 today: a fixed, scripted, open-loop pick-and-place controller (inverse kinematics, top-down grasp). It is
deterministic; it gives no verdict for pen, pencil, straw and chopstick and does not lift a box about 12 mm thin
or less. On the teacher's training answers 7,054 of 7,349 stage 3 passes also passed it. A pass means the arm
moved the object to the goal; a fail can be the controller's limit.

Files: private dataset repo `Chidera123/gemma4-lora-main-files`, folder `scenes_v0/`: `scenes.jsonl` (6,000 rows),
`mjcf.tar.gz` (5,826 compiled MuJoCo files), `pictures/` (200, 92 with a mesh), `montage.jpg`, `summary.json`.
Montage in the repo: `scenespec/media/scenes_v0_montage.jpg`.

## 2026-12-06. Bigger leaderboard (`scenespec/results/leaderboard_v2.json`; passed, checker stages 1 to 3)

| Row | dev /257 | set A /210 | generated /1,000 | seen / unseen of 500 | subsample /150 | seen / unseen of 75 | dollars per scene |
|---|---|---|---|---|---|---|---|
| Gemma 4 26B, plain prompt | 75 | 59 | 168 | 120 / 48 | 29 | 17 / 12 |  |
| Ours: v11 seed 0 adapter alone | 194 | 147 | 634 | 439 / 195 | 100 | 68 / 32 |  |
| Ours: v11 seed 0 with the self-splice | 203 | 147 | 647 | 439 / 208 | 102 | 68 / 34 |  |
| Ours: v11 seed 0 with the donor vote (official entry) | 213 | 157 | 653 | 439 / 214 | 103 | 68 / 35 |  |
| gpt-6.2-astra xhigh, plain prompt | 154 | 144 | 569 | 340 / 229 | 90 | 49 / 41 | 0.0114 |
| gpt-6.2-astra xhigh, few-shot v1 | 192 | 158 | 664 | 388 / 276 | 106 | 59 / 47 | 0.0412 |
| gpt-6.2-sol, plain prompt | 171 | 170 | 606 | 370 / 236 | 99 | 54 / 45 | 0.0021 |
| gpt-6.2-sol, few-shot v1 | 199 | 179 | 695 | 423 / 272 | 112 | 67 / 45 | 0.0098 |
| grok-4.7, plain prompt | 172 | 166 | 571 | 350 / 221 | 87 | 49 / 38 | 0.0242 |
| grok-4.7, few-shot v1 | 210 | 179 | 604 | 366 / 238 | 87 | 52 / 35 | 0.0165 |
| grok-4.3, plain prompt | 109 | 98 | 264 | 170 / 94 | 47 | 29 / 18 | 0.0028 |
| grok-4.3, few-shot v1 | 189 | 108 | 448 (of 999 answered) | 285 / 163 | 72 | 45 / 27 | 0.0027 |
| DeepSeek-V4-Pro (Nebius), plain prompt | 124 (of 253 answered) |  |  |  | 55 (of 149 answered) | 34 / 21 | 0.0088 |
| DeepSeek-V4-Pro (Nebius), few-shot v1 | 168 |  |  |  | 77 | 44 / 33 | 0.0061 |
| Kimi-K3.1-Pro (Nebius), plain prompt | 158 |  |  |  | 71 | 43 / 28 | 0.0035 |
| Kimi-K3.1-Pro (Nebius), few-shot v1 | 193 |  |  |  | 85 | 50 / 35 | 0.0079 |
| GLM-5.4 (Nebius), plain prompt | 133 |  |  |  | 57 | 35 / 22 | 0.0012 |
| GLM-5.4 (Nebius), few-shot v1 | 192 |  |  |  | 79 | 51 / 28 | 0.0034 |
| Nemotron-3-Ultra (Nebius), plain prompt | 92 |  |  |  | 45 | 28 / 17 | 0.0059 |
| Nemotron-3-Ultra (Nebius), few-shot v1 | 159 |  |  |  | 77 | 45 / 32 | 0.0092 |
| muse-spark-open (Nebius), plain prompt | 149 |  |  |  | 68 | 46 / 22 | 0.0053 |
| muse-spark-open (Nebius), few-shot v1 | 176 |  |  |  | 85 | 54 / 31 | 0.0050 |

Stages 1 to 3, one answer per task. gen1000: the 1,000 generated items, seed 20261206 (500 seen, 500 unseen); gen150: a fixed subsample of them (items whose index mod 20 is 0, 7 or 13: 75 seen, 75 unseen). Size ranges of set A and of the generated unseen names come from the OpenAI and xAI models, so models of those two labs are flattered there.

## 2026-12-06. Ministral 3 8B, preparation of a possible second entry (no branch, no manifest)

| Row | dev /257 | set A /210 |
|---|---|---|
| base, plain prompt | 25 | 11 |
| base, few-shot v0 | 55 | 40 |
| tuned seed 0, alone | 156 | 53 |
| tuned seed 0, self-splice | 162 | 71 |
| tuned seed 0, donor vote (three donors) | 178 | 81 |
| tuned seed 1, alone | 159 | 55 |
| tuned seed 1, self-splice | 165 | 78 |
| tuned seed 1, donor vote (three donors) | 174 | 79 |
| Gemma v11 seed 0, for comparison: base / alone / self-splice / donor vote | 75 / 194 / 203 / 213 | 59 / 147 / 147 / 157 |

| General checks | MMLU /1,000 | GSM8K /300 | IFEval /200 | Tool calls /200 |
|---|---|---|---|---|
| base Ministral | 692 | 227 | 107 | 162 |
| tuned, seed 0 | 679 | 215 | 114 | 161 |
| tuned, seed 1 | 678 | 183 | 93 | 157 |

| Job (gpu-job-b, H100) | What | Seconds | Dollars (seconds x 4.29 an hour) |
|---|---|---|---|
| `t_rb` | base answers to the 1,200 replay prompts and to the four general checks | 1,275.8 | 1.52 |
| `t_u0` | training seed 0, 8,707 rows, 2 epochs | 2,238.3 | 2.67 |
| `t_u1` | training seed 1, 8,707 rows, 2 epochs | 2,387.4 | 2.84 |
| `t_ev` | answers on dev and set A (base and both seeds), general checks for both seeds | 3,436.5 | 4.1 |
| Total | | 9,338.0 | 11.13 (cap 25) |

## 2026-12-06, night. The three fast donors are the official entry; test run plan updated

| Set | Alone | Self-splice | Donor vote (three fast donors) | Source |
|---|---|---|---|---|
| Dev, 257 | 194 | 203 | 214 | the eval command on Modal (`m_dev_f`, 948 s) |
| Set A, 210 | 147 | 147 | 156 | saved answers (`m_a_s0.json`), scored on the Mac |
| Generated 1,000, seed 20261206 | 634 | 647 | 654 | saved answers (`m_gen_ours.json`), scored on the Mac |
| Generated, seen 500 / unseen 500 | 439 / 195 | 439 / 208 | 439 / 215 | saved answers |

Time of the dev run: load 53, adapter answers 312, strength 0.5 pass 179, few-shot 327, direct 8, scoring and
checks 65. Eval time on generated items: about 4 minutes per 100 items with half unseen names, plus about 1 minute
to load (2,401 s for 1,000 items without the thinking answers).

**Test run plan, on the participant's go** (replaces the table of 2026-12-04; deadline December 13, 11:59 PM
Pacific). One H200 per job, 4.99 dollars an hour by the billing report. Every job from a fresh clone of the clean
branch with the eval command itself; each score is taken once.

| # | Job | What it runs | Seconds | Dollars |
|---|---|---|---|---|
| 1 | `t1a`, `t1b`, `t1c` | The judged command on the test set (300 tasks, 169 names outside the training list), seeds 0, 1 and 2 | 3 x 1,050 | 4.40 |
| 2 | `t2` | The same without `--adapter` (base Gemma), seeds 0, 1 and 2 | 3 x 300 | 1.25 |
| 3 | `t3` | Set B with the donor vote and with no adapter | 900 + 230 | 1.60 |
| 4 | `t4` | Fresh set, the same two runs | 330 + 120 | 0.65 |
| 5 | `t5` | Few-shot v0 row on all test tasks, scored on the Mac | 350 | 0.50 |
| | Total | about 1.7 GPU hours | 6,000 | about 8.40 |

One run of the judged command on the test set is now about 18 minutes with the adapter and about 5 without.

## 2026-12-06, night. Size skill experiment v12 (scored once; rule not met)

| Name split | Names |
|---|---|
| Held-out: drawn by the generator's default unseen bucket | 229 |
| Held-out: shares a head word or synset with one of those | 1,470 |
| Held-out: random 15 percent of the rest | 890 |
| Held-out, total | 2,589 |
| Training part (5,040 new names and the 146 v3u names) | 5,186 |

| Training set v12 | Rows |
|---|---|
| v11 rows | 8,729 |
| Size rows, one per training-part name | 5,186 |
| Scene rows for 2,788 new names (4,968 also pass stage 4) | 5,463 |
| New replay rows (1,500 prompts, 199 cut at the token limit) | 1,301 |
| Total (replay 2,263, 10.9 percent) | 20,679 |

Training: 3,116 s (seed 0) and 3,284 s (seed 1) on one H200.

| Passed, seed 0 / seed 1 / mean | Generated unseen /500 | Generated seen /500 | Set A /210 | Dev /257 |
|---|---|---|---|---|
| Needed (mean) | 255 | 430 | 164 | 212 |
| A: v12 alone | 242 / 235 / 238.5 | 448 / 446 / 447 | 161 / 168 / 164.5 | 192 / 196 / 194 |
| B: v12 with the all tuned vote | 271 / 256 / 263.5 | 448 / 446 / 447 | 171 / 179 / 175 | 204 / 208 / 206 |
| Information: v12 with the fast donors | 241 / 229 / 235 | 448 / 446 / 447 | 166 / 165 / 165.5 | 213 / 220 / 216.5 |
| Information: v12 with the self-splice | 241 / 233 / 237 | 448 / 446 / 447 | 169 / 165 / 167 | 203 / 212 / 207.5 |
| Current entry: v11 seed 0 with the fast donors | 215 | 439 | 156 | 214 |

Rule: A misses generated unseen and dev; B misses dev. Not met; the official adapter stays v11 seed 0.

| General checks | MMLU /1,000 | GSM8K /300 | IFEval /200 | Tool /200 |
|---|---|---|---|---|
| Base Gemma | 820 | 293 | 169 | 166 |
| Needed | 800 | 287 | 165 | 164 |
| v11 seed 0 | 813 | 293 | 167 | 168 |
| v12 seed 0 | 816 | 293 | 170 | 166 |
| v12 seed 1 | 811 | 293 | 170 | 168 |

## 2026-12-06, night. Ministral retry with three times the replay rows (rule not met)

| General checks | MMLU /1,000 | GSM8K /300 | IFEval /200 | Tool calls /200 |
|---|---|---|---|---|
| Base Ministral | 692 | 227 | 107 | 162 |
| Needed by the rule | 672 | 221 | 103 | 160 |
| First set (940 replay rows), seed 0 | 679 | 215 | 114 | 161 |
| First set, seed 1 | 678 | 183 | 93 | 157 |
| Retry (2,788 replay rows), seed 0 | 686 | 198 | 112 | 159 |
| Retry, seed 1 | 673 | 140 | 106 | 160 |

| Dev, 257 tasks (one code fence removed) | Alone | Self-splice | Donor vote (three donors) |
|---|---|---|---|
| First set, seed 0 | 156 | 162 | 178 |
| First set, seed 1 | 159 | 165 | 174 |
| Retry, seed 0 | 160 | 167 | 178 |
| Retry, seed 1 | 176 | 178 | 183 |

Set A was not scored for the retry (budget). Rule: not met. Mean dev score with the vote 180.5 (170 needed: met). Seed 0 fails tool use (159, 160 needed) and GSM8K (198, 221 needed); seed 1 fails GSM8K (140).

| Job (app `gpu-job-b`, one H100) | What | Seconds | Dollars |
|---|---|---|---|
| `t_rb2` | base answers to the 2,400 new replay prompts | 858.1 | 1.02 |
| `t_w0` | training seed 0, 10,555 rows, 2 epochs (training 2,821.2 s) | 2,824.3 | 3.37 |
| `t_w1` | training seed 1 (training 2,870.9 s) | 2,873.4 | 3.42 |
| `t_ev2` | both seeds: dev, set A, general checks; stopped by hand, only seed 0's general checks kept | 1,860.0 | 2.22 |
| `t_ev3` | dev answers for both seeds; MMLU and GSM8K for seed 1 | 882.6 | 1.05 |
| `t_ev4` | IFEval and tool prompts for seed 1 | 542.7 | 0.65 |
| Total | | 9,841.1 | 11.73 |

## 2026-12-06, late. v12 confirmed on 1,000 new items; the entry moves to v12 seed 0

1,000 new items, generator seed 20261208, default buckets. The unseen bucket holds only held-out names of the v12
split (500 of 500; the same 229 unseen names as the seed 20261206 items; no sentence shared with them). The eval
command's own path on one Modal H200 (`m_g8_base`, `m_g8_v11`, `m_g8_v12`).

| Passed of 1,000 (seen / unseen of 500) | Alone | Self-splice | Official method |
|---|---|---|---|
| Base Gemma | 156 (110 / 46) | | |
| v11 seed 0 | 632 (440 / 192) | 653 (440 / 213) | 662 (440 / 222) |
| v12 seed 0 | 686 (444 / 242) | 676 (444 / 232) | 679 (444 / 235) |

Rule (logged first): at least 15 more with the official method, seen bucket not more than 5 below. 679 against 662
(17 more), seen 444 against 440: **met**. With v12 the adapter alone scores above the official method on these
items (686 against 679).

**What moved to v12 seed 0:** the checkpoint repo (v12 seed 0 at the root, v11 in the folder `v11`), `sft_v12.jsonl`
in the private dataset repo and in `scenespec/large_files.json`, the manifest (run and training command, 52
minutes, dataset code, points, notes, limitations, generated_with, builds_on), `SUBMISSION.md`, both card drafts,
the recipe file, the default of `--vote_names` (`train_names_v12.json`), `RL_HANDOFF.md`, and the contamination
report (`scenespec/results/contamination_v1.json`). `final_review` stays false.

**Test run plan:** the table of 2026-12-06 stands with the v12 adapter (about 8.40 dollars). The test set has 169
tasks with names outside the training list under either names file (131 tasks with a training name).

Contamination with training set v12 (sentences and names only; near duplicate = not exact and word-set Jaccard 0.8
or more with a training sentence):

| Set | Tasks | Exact | Near | Object names | Names in training | Tasks with a training name |
|---|---|---|---|---|---|---|
| dev | 182 | 0 | 20 | 33 | 22 | 100 |
| dev2 | 75 | 0 | 9 | 15 | 0 | 0 |
| test | 300 | 0 | 36 | 88 | 24 | 131 |
| fresh | 69 | 0 | 10 | 23 | 0 | 0 |
| set A | 210 | 0 | 67 | 70 | 0 | 0 |
| set B | 210 | 0 | 53 | 70 | 0 | 0 |
| generated 1,000, seed 20261206 | 1,000 | 0 | 0 | 375 | 146 | 500 |
| generated 1,000, seed 20261208 | 1,000 | 0 | 1 | 375 | 146 | 500 |

Training set v12: 20,679 rows, 13,230 scene rows, 8,206 distinct sentences (2,744 in v11), 885 distinct sentences
with the object masked (the same 885 as v11), 2,934 names with a scene row. Near duplicates rose with the new
sentences (v11: dev 19, dev2 6, test 32).

## 2026-12-07. v12 clean rerun and rehearsal; v13 (rule not met)

| Dev, 257 tasks, eval command on one H200 | Training s | Alone | Self-splice | Donor vote |
|---|---|---|---|---|
| v12 seed 0, submitted (`m_v12s0`) | 3,115.9 | 192 | 203 | 213 |
| Clean rerun from a fresh clone (`m_clean3`), all answers identical | | 192 | 203 | 213 |
| Retrained from the clean branch (`m_re2`), 73 of 257 answers identical | 3,186.9 | 189 | 210 | 221 |

| Training set v13 | Rows |
|---|---|
| v12 rows | 20,679 |
| Range rows, one per training-part name | 5,186 |
| New scene rows, rows 3 to 6 of a name (10,913 built, cap 9,000; 8,109 also pass stage 4) | 9,000 |
| Fit rows (median shrink factor 0.86; 1,698 also pass stage 4) | 1,885 |
| New replay rows (2,100 prompts, 209 cut at the token limit) | 1,891 |
| Total (replay 4,154, 10.8 percent) | 38,641 |

| Passed: seed 0 / seed 1 / mean | Dev /257 | Set A /210 | Generated |
|---|---|---|---|
| Needed (mean, official method) | 214 | 170 | seen 442, unseen 250 |
| v13, official method | 219 / 222 / 220.5 | 168 / 170 / 169 | not run |
| v13 alone | 193 / 203 | 159 / 161 | not run |
| v13 self-splice | 208 / 209 | 172 / 173 | not run |
| v12 seed 0 / seed 1, official method | 213 / 220 | 166 / 165 | |

Rule not met (set A, by 1 on the mean). v13 is closed by the participant (2026-12-07).

## 2026-12-07. Multi-object extension, spec v1 (rule met; the entry is not touched)

Code `scenespec/multi/`. Training rows built with no model: 6,000 (3,000 clutter, 3,000 two object; 4,012 rows with
2 objects, 968 with 3, 1,020 with 4; 2,887 names), all pass checker v1 stages 1 to 3; on a sample of 300, stage 4
passes 228 (clutter 128 of 147, two object 100 of 153). Training set 26,679 rows (20,679 official v12 rows), seed 0,
5,071.9 s on one H200. Test set v1: 300 items, seed 20261209, 75 per cell.

| Passed of the items (stages 1 to 3) | All 300 | Clutter 150 | Two object 150 | Training names 150 | Held-out name 150 | Stage 4 passes |
|---|---|---|---|---|---|---|
| Base Gemma, plain v1 prompt | 1 | 1 | 0 | 0 | 1 | 1 |
| Base Gemma, few-shot v1 prompt | 6 | 2 | 4 | 1 | 5 | 6 |
| Tuned adapter, plain v1 prompt | 168 | 79 | 89 | 115 | 53 | 134 |
| gpt-6.2-sol, few-shot v1 prompt | 122 | 57 | 65 | 65 | 57 | 108 |

| Tuned adapter by cell | Training names | Held-out name |
|---|---|---|
| Clutter | 51 of 75 | 28 of 75 |
| Two object | 64 of 75 | 25 of 75 |

First failed check, tuned: object sizes 104, a task object does not fit 9, objects overlap 7, out of bounds 5.
Base few-shot: object sizes 230, out of bounds 21, wrong keys 17. Dev in the v0 format with the new adapter: 198,
212, 220 (entry 192, 203, 213). Pictures and clip: `scenespec/media/multi_v1/`. sol cost 2.24 dollars.
## Policy test (part 2 of the December 7 block): notes for NOTES.md and MODAL_LOG.md

Modal jobs (app `cpu-job` for CPU, `gpu-job` for the one GPU job). Billing summary, ephemeral apps: 173.15 before the first job, 184.35 after the last (the main thread's jobs ran in the same window, so this does not isolate the part).

| Job | Where | What | Estimate, dollars | Actual | Result |
|---|---|---|---|---|---|
| record | `cpu-job`, 90 chunks of 60 scenes, 2 cores each, up to 40 containers | scripted controller replayed in 5,383 scenes, every control frame returned | under 0.15 | 2 min 1 s wall; under 2.7 core-hours, about 0.13 | 5,383 of 5,383 succeeded; 1,162,728 pairs |
| test | `cpu-job`, 14 chunks | 8 policies closed loop on test set one (500) and test set two (300) | under 0.10 | 9 min 26 s wall; about 4.4 core-hours, about 0.21 | table below |
| `p_y` | `gpu-job`, H100 | base Gemma on 2,000 sentences, plain (batch 16, 899.7 s) and few-shot (batch 8, 2,094.0 s) | 4.65 | 3,067.8 s, about 3.66 | answers saved |
| yield checks | `cpu-job`, 34 chunks, twice | the scale run's check and recordings for the two base piles | under 0.20 | about 4 min wall each; about 0.43 | 1,091 and 1,563 usable |
| yield test | `cpu-job`, 9 chunks | 3 pile policies on test set one | under 0.10 | about 5 min wall; about 0.07 | 58, 318, 395 of 500 |

Part total: about 4.7 dollars of the 12 (GPU 3.66; CPU about 0.85 at 0.0473 dollars a core-hour, plus memory, taken as about 1).
Training ran on the Mac's processor: about 50 s a policy (30,000 steps, batch 512), 11 policies and 3 validation policies.

Recordings: 5,383 scenes, 216 pairs each, 1,162,728 pairs; 863,736 after idle frames are left out. Not in git (50 MB, in the scratchpad `policy/recordings`); the split, code, result file, one policy's weights and the clip are in git.

| Split | Scenes | Object names |
|---|---|---|
| Training | 4,583 | 1,579 |
| Test set one (names in no training scene) | 500 | 472 |
| Test set two (training names, spec of no training scene) | 300 | 84 |
| Validation (training scenes outside the 1,000 subset) | 100 | |

| Training scenes | Test one: seed 0 | seed 1 | mean | Test two: seed 0 | seed 1 | mean |
|---|---|---|---|---|---|---|
| 50 | 60.2 | 71.8 | 66.0 | 57.7 | 68.3 | 63.0 |
| 200 | 75.2 | 77.8 | 76.5 | 75.7 | 79.7 | 77.7 |
| 1,000 | 82.6 | 75.4 | 79.0 | 88.7 | 86.0 | 87.3 |
| 4,583 (all) | 79.0 | 80.2 | 79.6 | 89.0 | 92.0 | 90.5 |
| Scripted controller (ceiling, by selection) | 100 | 100 | 100 | 100 | 100 | 100 |

Rule: all scenes 79.6 on test set one (half or more: yes); gain over the 50 scene policy 13.6 points on the mean of two seeds (18.8 and 8.4 by seed), 15 needed: not met.
Validation (1,000 scene policy, seed 0, 100 scenes): 56 with every frame, 73 with the first idle rule, 93 with the final idle rule.

| Yield, same 2,000 sentences | Usable recordings | Policy on test set one |
|---|---|---|
| Base Gemma, plain prompt | 1,091 | 58 of 500 (11.6) |
| Base Gemma, few-shot prompt | 1,563 | 318 of 500 (63.6) |
| Our model (scale run, v11 seed 0, fast donors) | 1,773 | 395 of 500 (79.0) |

Files: `scenespec/policy/` (env.py, split.py, split_v0.json, train.py, run_local.py, report.py, clip.py, yield_compare.py, yield_tasks_v0.jsonl, weights/nall_s0.npz), `scenespec/cloud/policy_job.py`, `scenespec/results/policy_v0.json`, `competition/writeup_material/10_policy_success.{md,csv,png}`, `10_policy_yield.{md,csv}`, `scenespec/media/policy_v0_clip.mp4`.

## Policy test add-on: changed tasks (prepared; generation not run, waits for the participant)

- Files: `scenespec/policy/changes.py` (tasks and report), `scenespec/policy/changes_tasks_v0.jsonl` (400 sentences: 100 seeds, 100 new object, 100 new target, 100 new layout), mode `changes` in `scenespec/cloud/policy_job.py`, `scenespec/policy/weights/nall_s1.npz`.
- Generation, not run: the eval command with the official adapter on the 400 sentences, one H100: 38 sentences get the donors; estimate about 500 s, about 0.60 dollars.
- CPU job estimate: 400 scenes, checks and 2 policies, 7 chunks, about 6 minutes, under 0.10 dollars.

### Add-on run (2026-12-07): outcome, descriptive only, no rule

| Job | Where | Estimate | Actual | Result |
|---|---|---|---|---|
| `p_chg` | `gpu-job`, H100 | about 650 s, 0.80 dollars | 890.7 s, about 1.06 dollars | 400 scenes written by v12 seed 0 with the donor vote (the eval's own lines against the size ranges: 335, 330, 330 of 400) |
| changes | `cpu-job`, 7 chunks, 2 cores | about 6 minutes, under 0.10 dollars | about 5 minutes, about 0.06 dollars | 384 of 400 kept |

Billing summary, ephemeral apps: 187.91 before, 191.13 after (other jobs ran alongside). Add-on total about 1.12 dollars of the 2.

| Kind | Sentences | Kept (verified through stage 3) | Scripted controller | Policy seed 0 | Policy seed 1 | Policy mean, percent |
|---|---|---|---|---|---|---|
| Seed task, same sentence | 100 | 98 | 98 of 98 (100) | 88 (89.8) | 89 (90.8) | 90.3 |
| Same task, reworded sentence | 100 | 95 | 95 of 95 (100) | 85 (89.5) | 89 (93.7) | 91.6 |
| Same object, different target | 100 | 93 | 93 of 93 (100) | 82 (88.2) | 81 (87.1) | 87.7 |
| New object, same target | 100 | 98 | 91 of 98 (92.9) | 72 (73.5) | 76 (77.6) | 75.5 |

Reworded sentences: 35 of the 95 kept scenes have the same spec as the seed's scene; on the 60 that differ the policy mean is 94.2. The seeds' own scale-run scenes (v11): 91 and 94 of 100.
Files: `scenespec/results/policy_changes_v0.json`, `competition/writeup_material/12_policy_changes.{md,csv,png}`.

## 2026-12-07. The entry moves to the multi-object adapter (v12 rows plus 6,000 v1 rows, seed 0)

| Gate (official method, v0 format) | Needed | Multi-object adapter | v12 seed 0 |
|---|---|---|---|
| Set A /210 | 164 | 168 (alone 171, self-splice 180) | 166 |
| 1,000 items of seed 20261208 | 669 | 690 (alone 687, self-splice 702) | 679 |
| Seen bucket /500 | 439 | 452 (unseen 238) | 444 |
| MMLU /1,000 | 800 | 817 | 816 |
| GSM8K /300 | 287 | 290 | 293 |
| IFEval /200 | 165 | 171 | 170 |
| Tool use /200 | 164 | 164 | 166 |

| Dev /257 and the second multi-object test /300 | Training s | Alone | Self-splice | Donor vote | Multi-object |
|---|---|---|---|---|---|
| Submitted adapter (`m_m1`, `m_m1b`) | 5,071.9 | 198 | 212 | 220 | 155 |
| Retrained from a fresh clone of the clean branch (`m_re3`) | 5,075.3 | 196 | 209 | 223 | 160 |
| Needed by the rule | | | | 208 | 150 |

Overlap of the multi-object tests with the 6,000 v1 training rows: first test exact 0, near 0, names changed only
21, template shared 169 of 300; second test 0, 0, 0, 0. Second test: tuned 155, base few-shot 14. First test: tuned
168, base few-shot 6, base plain 1, sol few-shot 122, grok few-shot 84.

What moved: checkpoint repo (the adapter at the root, v12 in folder `v12`), `sft_multi_v1.jsonl` in the private
dataset repo and the large files list, the manifest (commands, 85 minutes, dataset code, 14 points with three for
the multi-object extension and its commands in the notes), `SUBMISSION.md`, both card drafts, the recipe file,
`RL_HANDOFF.md`, the v0 contamination report (`contamination_v2.json`: counts unchanged from v12). The eval command,
the test set, the v0 generator and the names file of the vote are unchanged. `final_review` is false.

**Test run plan:** the table of 2026-12-06 stands with this adapter (about 8.40 dollars; one run of the judged
command on dev took 859 s).

## 2026-12-07, afternoon. Second multi-object test with API rows; self-improvement round 1; neutral policy test

| Second multi-object test, passed of 300 | All | Training names /150 | Held-out name /150 | Stage 4 passes |
|---|---|---|---|---|
| Base Gemma, few-shot | 14 | 10 | 4 | 13 |
| Adapter (the entry), plain prompt | 155 | 104 | 51 | 125 |
| gpt-6.2-sol, few-shot | 119 | 72 | 47 | 107 |
| grok-4.7, few-shot | 78 | 48 | 30 | 67 |

| Self-improvement, passed of 300 | Round 0 | Round 1 |
|---|---|---|
| Second test (batch 8) | 155 | 163 |
| First test (batch 32) | 167 | 169 |

Round 1 answers kept: 2,664 of 4,000 (66.6 percent). Round 2 not run; rule undecided. Retrain of round 0: 160 on the
second test.

| Neutral policy test (500 scenes no model wrote), success percent | Neutral | Test set one |
|---|---|---|
| Scripted controller | 86.4 | 100 by selection |
| Policy on base Gemma's scenes, plain prompt | 12.0 | 11.6 |
| Policy on base Gemma's scenes, few-shot | 3.6 | 63.6 |
| Policy on our model's scenes, same 2,000 sentences | 3.2 | 79.0 |
| Policy on our model's scenes, all 4,583 (seeds 0 and 1) | 6.8 and 4.6 | 79.0 and 80.2 |

660 drawn, 500 kept. Our model writes the object at x 0.42 in 90 percent of its scenes and yaw 0 in 97 percent.

## 2026-12-07, night. Submission dry run (check only; nothing public changed)

| Check | Finding |
|---|---|
| Files over 10 MB, tracked on `work` and in its history | 5: `scenespec/data/sft_v5.jsonl` (18.9 MB), `sft_v6a.jsonl` (17.8), `sft_v3u.jsonl` (14.0), `sft_v7.jsonl` (14.0), `sft_v6b.jsonl` (11.7). The clean submission branch leaves them out (largest file there 8.3 MB). |
| Secrets in the full history of `work` and the clean branch (14,901 blobs; known key values from .env and the key patterns) | 3 matches, all in one upstream Halo test file (`packages/whitehalo/tests/test_tcp_transport.py`, a dummy `user:` login in a URL); 0 real secrets. |
| `submission.yaml` | Every template key present; the one extra key is `extra.model`, inside the free-form `extra` map. `run.command` trains, `finetune.eval_command` is the eval, `partner_tracks` modal, firecrawl, nebius, and `partner.used` names all three. Empty until later: `result.baseline`, `result.value`, `result.repeats`, `writeup`, `finetune.post`, `trajectories`, `partner.url`, `partner.video` (the `optimization.*` fields do not apply to ft-gemma). "Platforms used" belongs in the writeup. |
| Card drafts | Both say they are for the White Circle Halo competition and that the model was trained with Halo. Licences still to check: the base model's terms, DROID metadata, YCB Table II, THINGS / Open Images / Objects365 / WordNet, the astra and grok size outputs, alpaca (CC BY-NC 4.0), glaive (Apache-2.0), and each card's own licence line. |
| Eval command from a fresh clone of the clean branch (b81c6c3f), Halo image, no login, empty cache, on dev | Starts cleanly: the MuJoCo bootstrap, the size lookup and the base model download (12 files, public and not gated) ran with no login; it stopped only at moving the weights to a GPU, since this check ran on CPU. The adapter repo and the dataset repo are still private, so without a login the adapter download would fail today; they must be public on submission day. |

**Checklist for submission day, in order:**
1. Test run on the participant's go (plan of 2026-12-06, about 8.40 dollars): the judged command on the test set, three seeds, base and adapter; set B and the fresh set once. Fill `result.baseline`, `result.value`, `result.repeats`, and the test points.
2. Confirm each licence still marked to check and set the cards' licence lines.
3. Make public: the checkpoint repo `Chidera123/gemma4-26b-a4b-lora-main`, the dataset repo `Chidera123/gemma4-lora-main-files` (and the shape repo only if pictures are to be reproducible; it is not needed to train or score). Publish the two cards.
4. Rerun the eval command from a fresh clone with no login on GPU (the final rerun of the plan) and check it scores.
5. Writeup on a public Space or Lovable, with the team lead and a Platforms used section; put its address in `writeup`.
6. X post; its address in `finetune.post`. Optional: the demo address in `partner.url`, the video in `partner.video` (make the demo public with DEMO_PUBLIC=1 and the publisher's private check lifted, only on the participant's word).
7. Trajectories: rerun `scenespec/tools/prepare_trajectories.py` on the final session logs (seven known secrets to remove), check 0 left, attach, list in `trajectories`.
8. Rebuild the clean branch, run the repo scan (no secret, no file over 10 MB, changed files under 100 MB), name the branch in `SUBMISSION.md`, set `final_review` only when the participant says so.
9. Push to the public fork only on the participant's word, well before the deadline. Note: AGENTS.md says "well before Dec 10, 11:59 PM CET"; the participant confirmed December 13, 11:59 PM Pacific on 2026-12-06 — confirm which date the App applies before pushing late.
10. Check the private copy's collaborators are exactly the team; push nothing after the cutoff.

## 2026-12-07, night. Delivery video: v6

**The delivery video is v6:** private dataset repo `video_v0/entry_video_v6.mp4` (79.5 s, 1080p, 30 frames a
second), short cut `scenespec/media/video_v6/entry_video_v6_short.mp4` (24 s), frame sheet
`scenespec/media/video_v6/entry_video_v6_frames.jpg`, shot list `scenespec/media/video_v6/entry_video_v6_shot_list.json`
(its first row marks it as the delivery). v0, v2, v3, v4 and v5 stay in the dataset repo as alternates; v1 was
deleted.

| Shot | Seconds | Task ids |
|---|---|---|
| 1 Pipeline (answer panel, four check badges, close camera) | 9.0 | dev_v0_0004 |
| 2 Base beside ours: wrong size, no scene built, target too small | 15.0 | dev_v0_0075, dev_v0_0063, dev_v0_0005 |
| 3 Colour reel, 12 library categories | 12.0 | dev_v0_0004, 0016, 0017, 0047, 0082, 0088, 0120, 0124, 0132, 0143, 0154, 0168 |
| 4 Scoreboard wall (75 / 220, 59 / 168, 14 / 155) | 19.5 | every task of dev, held-out set A and the second multi-object test |
| 5 Multi-object | 11.8 | multi_20261212_0017 (cherry tomato and safety padlock from the library, ten rod a box; the recorded run passes every arm check) |
| 6 Real next to sim | 9.2 | droid_02540, droid_02783, droid_02569, droid_02249 |
| 7 End card | 3.0 | numbers from the manifest and the writeup folder |

## 2026-12-07, night. Delivery video: v7 (replaces v6 as the delivery; v6 kept)

**The delivery video is v7:** private dataset repo `video_v0/entry_video_v7.mp4` (114.4 s, 1080p). Short cut
`video_v0/entry_video_v7_short.mp4` (26 s: shot 1, shot 5, the dev wall). Social loop
`scenespec/media/video_v7/entry_video_v7_loop.mp4` (10 s, 1280 x 720). GIFs `entry_video_v7_{h1,loop,o6}.gif`, all
under 5 MB. Frame sheet `entry_video_v7_frames.jpg`, one still every 2 s. Shot list `entry_video_v7_shot_list.json`
(its first row marks it as the delivery). Empty captions `entry_video_v7_captions.vtt`. Selection and numbers are in
`scenespec/results/video_v7.json`; the rules are in `scenespec/video/shots_v7.json`.

| Shot | Seconds | Content |
|---|---|---|
| 1 Hook | 0.0-5.0 | dev2_v0_lighter_00, base, sizes in range fails |
| 2 Title card | 5.0-7.5 | voiceover gap |
| 3 Problem | 7.5-28.0 | 4 more worst size errors, 2 worst fits (dev_v0_0005, 0010), broken output dev_v0_0045, failure bar (gap 25.0-28.0) |
| 4 Why | 28.0-38.0 | size chart, base 82.4% in band, ours 92.5% (gap) |
| 5 Fix | 38.0-53.0 | the 5 worst size errors, before and after, with number lines |
| 6 One take | 53.0-69.4 | dev_v0_0004 at real speed |
| 7 Proof | 69.4-88.4 | definition (gap 69.4-72.4), three walls, the 1,000 fresh items bar |
| 8 Still fails | 88.4-96.4 | dev_v0_0022 (object size), dev_v0_0059 (target size) |
| 9 What you get | 96.4-111.4 | colour reel, multi-object, real next to sim (episode 60 only), 6,000 montage |
| 10 End card | 111.4-114.4 | gap |

## 2026-12-07, night. Delivery video: v8 (replaces v7 as the delivery; v7 kept)

**The delivery video is v8:** private dataset repo `video_v0/entry_video_v8.mp4` (93.9 s, 1080p). Short cut
`video_v0/entry_video_v8_short.mp4` (23.5 s: shot 1, shot 5, the dev wall). Social loop
`scenespec/media/video_v8/entry_video_v8_loop.mp4` (10 s, 1280 x 720, the hook beside its fixed version). GIFs
`entry_video_v8_{h1,loop,f5}.gif`, all under 5 MB. Frame sheet, shot list (first row marks the delivery), and empty
captions file, all in `scenespec/media/video_v8/`. Numbers: `scenespec/results/video_v8.json`; rules:
`scenespec/video/shots_v8.json`.

| Shot | Seconds | Content |
|---|---|---|
| 1 Hook | 0.0-5.0 | dev_v0_0005 fork into the red bowl, base, arm fails (picked as the opening example) |
| 2 Title card | 5.0-7.5 | voiceover gap |
| 3 Problem | 7.5-25.0 | 4 worst fits (dev_v0_0030, 0047, 0180, dev2_v0_toothpaste_02), already in goal dev_v0_0000, broken output dev_v0_0045 |
| 4 Failure bar | 25.0-31.0 | voiceover gap |
| 5 Fix | 31.0-46.0 | the same 5 sentences before and after |
| 6 One take | 46.0-62.4 | dev_v0_0004, real speed |
| 7 Proof | 62.4-74.4 | definition (gap 62.4-64.9), walls, fresh-items bar |
| 8 Still fails | 74.4-80.4 | dev_v0_0022, dev_v0_0059 |
| 9 What you get | 80.4-90.9 | 6 colour reel scenes, multi-object, real next to sim (episode 60), 6,000 montage |
| 10 End card | 90.9-93.9 | voiceover gap |

## 2026-12-07, night. Delivery video: v9 (replaces v8 as the delivery; v8 kept)

**The delivery video is v9:** private dataset repo `video_v0/entry_video_v9.mp4` (93.9 s) and
`video_v0/entry_video_v9_short.mp4` (23.5 s); loop, GIFs, frame sheet, shot list (first row marks the delivery) and
empty captions in `scenespec/media/video_v9/`. Same scenes and timing as v8 (table above): no footprint plate, failed
checks in plain words. Details: `scenespec/results/video_v9.json`.

## 2026-12-07, night. Delivery video: v10 (replaces v9 as the delivery; v9 kept)

**The delivery video is v10:** private dataset repo `video_v0/entry_video_v10.mp4` (121.4 s) and
`video_v0/entry_video_v10_short.mp4` (25 s). Loop, GIFs, frame sheet and shot list (first row marks the delivery) are
in `scenespec/media/video_v10/`. No voiceover: the explanation is on screen. Order: hook 0-5 s; explainer 5-15; one
example at real speed 15-33.4; before fine-tuning (4 worst fits, already in goal, broken output) 33.4-60.4; failure
bar 60.4-66.4; same sentences after fine-tuning 66.4-88.9; walls and fresh items 88.9-100.9; still fails
100.9-106.9; more scenes 106.9-118.4; end card 118.4-121.4. Details: `scenespec/results/video_v10.json`.

## 2026-12-08. Delivery video: v11 (replaces v10 as the delivery; v10 kept)

**The delivery video is v11:** private dataset repo `video_v0/entry_video_v11.mp4` (121.4 s) and
`video_v0/entry_video_v11_short.mp4` (25 s); loop, GIFs, frame sheet and shot list (first row marks the delivery) in
`scenespec/media/video_v11/`. Same order as v10. Shapes: resting pose only, same kind only, one variant per object
on both sides, else the plain box. New worst fits: dev_v0_0010 (fork), dev_v0_0120 (brush), dev2_v0_toothpaste_03,
dev_v0_0048 (carrot). Details: `scenespec/results/video_v11.json`.

## 2026-12-08. Freeze block: licences, test run cost, platforms, deadline wording (no paid call)

**Licences, from each official source (cards not edited):**

| Item | Licence | Source | Limit on use |
|---|---|---|---|
| google/gemma-4-26B-A4B-it | Apache 2.0 | HF card; ai.google.dev/gemma/docs/gemma_4_license | none beyond Apache notice |
| DROID episode metadata | CC BY 4.0 | DROID paper (arXiv 2403.12945), authors' release statement | attribution |
| YCB object and model set | CC BY 4.0 | AWS Open Data registry listing of YCB | attribution |
| LVIS v1 category list | CC BY 4.0 (annotations) | lvisdataset.org (via mirrors; official page not fetched) | attribution |
| Open Images class list | CC BY 4.0 (annotations, Google LLC) | storage.googleapis.com/openimages/web/factsfigures_v7.html | attribution |
| Objects365 category list | annotations CC BY 4.0; page says "available for the academic purpose only" | objects365.org/download.html | academic-purpose wording; flag |
| THINGS concept list | OSF lists "Other"; papers: freely available for academic purposes; parts CC0 | osf.io/jum2f | unclear; flag |
| WordNet 3.1 | WordNet licence (permissive, commercial use allowed) | Princeton licence text (SPDX WordNet) | keep notice; no Princeton name in ads |
| gpt-6.2-astra / sol outputs | OpenAI Services Agreement | openai.com/policies/services-agreement | no use of Output to develop models that compete with OpenAI (except Permitted Exceptions); flag |
| grok-4.7 outputs | xAI Enterprise Terms | x.ai/legal/terms-of-service-enterprise (blocked to fetch; per search snippet) | current terms reportedly bar training AI on Output unless an Order Form allows; flag, participant to read |
| tatsu-lab/alpaca | CC BY-NC 4.0 (data); research use only | HF card; stanford_alpaca README | non-commercial; flag |
| glaiveai/glaive-function-calling-v2 | Apache 2.0 | HF card | none |
| openai/gsm8k | MIT | HF card | none |
| nvidia/USDCraft-10K | Apache 2.0 (each object also carries an asset_license field) | HF card | none |
| MuJoCo Menagerie Franka Panda (370c4396) | Apache 2.0; Robotiq 2F-85 BSD-2-Clause | franka_emika_panda/LICENSE, robotiq_2f85/LICENSE | keep notices |

**Test run cost (not run):** judged command on test_v0 (300 tasks), adapter about 1,050 s and base about 300 s per seed on
one H200. Modal at 4.99 dollars an hour: one seed both sides about 1.90 dollars plus container starts (about 2.2);
three seeds both sides about 5.60 (about 6.2 with starts). Nebius: no AI Cloud account or CLI in this project; the only
Nebius access is Token Factory (inference API, about 1.48 of the 25 dollars of credit left), which cannot run the eval
command. Nebius on-demand H200 is listed at 3.50 to 5.40 dollars an hour (sources disagree), similar cost if an
account with credit existed. Modal balance: billing summary credits used 214.04 (ephemeral 212.35, deployed web-job
1.69); earlier balances counted only ephemeral apps, so the balance is about 15.96, under the 17 floor.

**Deadline wording in the repo:** README.md:28 "Dec 10, 11:59 PM CET (10:59 PM UTC) | Cutoff. Your final code must be
in your public fork before this time"; README.md:217; AGENTS.md:37 and :218; competition/submission.yaml:9-10;
competition/setup.sh:396. All say Dec 10, 11:59 PM CET. DECISIONS.md 2026-12-06 records the participant's reading of
the guide and FAQ: December 13, 11:59 PM Pacific.
