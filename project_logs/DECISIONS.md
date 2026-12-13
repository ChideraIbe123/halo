# Decisions

Short dated entries: the decision, the reason, what was considered and rejected.

## 2026-12-01. Scene spec generator, not a repair agent

- Decision: Gemma writes a full JSON scene spec from a task label. A trusted compiler and a staged checker do the
  rest. We do not build a scene repair loop.
- Earlier results that led here, confirmed in `rl-gym/docs/RESULTS.md` on 2026-12-01:
  - Nov 12 repair agent: the rules proposer repaired 4 of 73 DROID scenes (lines 1460-1461), GPT-5 repaired 3 of
    62 more (1465-1466), GPT-5 with vision repaired 0 and was stopped after 20 (1503-1505). The log's conclusion:
    the bounded parameters were the limit, not the proposer.
  - Correction to our notes: the agent had nine bounded parameters in about five families
    (`rl-gym/src/rlgym/agentic_scene.py:45-49`), not five knobs.
- Replay success is a weak signal: per our notes it passes 58 percent of really successful episodes and 49 percent
  of really failed ones. Not rechecked against files yet. We do not treat a replay pass as ground truth and do not
  claim a generated scene reconstructs the original recording.
- Rule: numbers in our notes are unverified until rechecked against the files.

## 2026-12-01. Track and model

- `track: ft-gemma`, `partner_tracks: [modal, firecrawl]`, `extra.model: google/gemma-4-26B-A4B-it`.
- Acknowledgment recorded for @ChideraIbe123. Commit `24014bad`.

## 2026-12-01. Prompts come from DROID's task labels, not the argus-lite label files

- Finding: `argus-lite/runs/droid_e5b/*.json` hold only `i, gold, votes, cost_usd`. No task text. Only 93 of
  those 200 episodes have a task string in DROID's metadata.
- Decision: read the `tasks` column of DROID's episode metadata (95,658 episodes, 74,740 non-empty strings,
  48,536 distinct after normalising). The 200 labelled episodes are kept out of training.
- Rejected: using only the 200 labelled episodes. Too few tasks to train on and split.

## 2026-12-01. Hold out by object, not only by episode

- Decision: a set of object names and a set of object+target pairs never appear in training. Results are always
  reported separately for seen objects, unseen objects and unseen pairs.
- How (`scenespec/tasks/build_split.py`, split `split_v0`):
  - A held-out object name may not appear anywhere in a training label, in any role. Labels whose target is a
    held-out name go to `eval_unseen_target`; labels that only mention one are excluded.
  - Names are folded to a head noun first (last word, with a small spelling and two-word table), so "blue toy"
    and "plush toy" are the same name.
  - Held-out names are chosen by a fixed hash, 20 percent of each stratum (frequency tier x covered by the
    rl-gym noun table). The 15 most common targets are not eligible, because holding one out removes every task
    that uses it.
  - Held-out pairs are 10 percent of pairs with at least 3 labels; both members still appear in training in
    other pairs.
  - Rewordings of the same task (same object phrase, relation, target phrase) always share a bucket.
- Known weakness: `eval_seen` tasks can differ from a training task only by a colour word. The unseen buckets are
  the ones that test generalisation.

## 2026-12-01. No circularity in the plausibility rule

- Rule: the size bounds the checker applies to an object must not be the values the model trained on for that
  object.
- How: Firecrawl sources are split into two disjoint pools by URL. The teacher pool may feed training targets.
  The checker pool feeds bounds only. For held-out objects, bounds come only from sources the teacher never saw.
  Every frozen value records its pool and its source URL.
- Reason: otherwise the model could pass the plausibility check by memorising the checker's own numbers, and the
  check would measure recall of the training set.

## 2026-12-01. rl-gym code is copied in, Menagerie assets are fetched

- Decision: copy the rl-gym source files the compiler needs into `scenespec/sim/` in one commit marked as
  pre-existing code, to be disclosed in `notes`. The Menagerie robot models are not committed; a script fetches
  them at commit `370c4396`.
- Rejected: committing the assets (39 MB of the 100 MB the rules allow for changed files); importing from
  `~/Documents/rl-gym` by path (Modal jobs and the judges could not run it).
- Licence note: Menagerie Panda is Apache-2.0, Robotiq 2F-85 is BSD-2-Clause. rl-gym's `docs/LICENSE_AUDIT.md`
  lists the Robotiq as Apache-2.0, which is wrong.

## 2026-12-01. Real cylinder and capsule geoms in the wrapper

- Finding: `build_model` always builds the object as a box (`rl-gym/src/rlgym/sim_replay.py:197`).
- Decision: the spec's `shape` field must change the simulated geometry, so the wrapper adds cylinder and capsule
  geoms. Planned in task 3, with a time estimate before any of it is written.
- Rejected: a box-only spec. It makes the task too easy and the shape field dishonest.

## 2026-12-01. Logs live in `project_logs/` at the repo root

- The participant asked for this folder. CLAUDE.md's rule that markdown lives only in `agent-docs/`, `human-docs/`,
  `skills/` and `competition/` is written for pull requests to `whitecircle/halo`, which competition work never
  opens.

## 2026-12-01. Official eval does not depend on MuJoCo

- MuJoCo is in neither `pyproject.toml` nor `uv.lock`, and the judges' rerun installs nothing. We asked the
  organizers and have no answer.
- Decision until they answer: the official `eval_command` runs checker stages 1 and 2 in pure Python and numpy,
  scored against references verified offline. MuJoCo results are reported separately in the writeup.

## 2026-12-01. Headline numbers are the unseen buckets

- Unseen-object and unseen-pair results are the headline. Seen-object results are secondary, because a seen eval
  task can differ from a training task by one colour word.

## 2026-12-01. Test the template before adding cylinders and capsules

- Order: spec v0, checker stages 1 to 3 with boxes, then the template on the 20 pilot tasks. Cylinders and
  capsules come after.
- Reason: if the template's default 3 cm box passes the plausibility rule for most objects, the task is too easy
  and the plan changes. That has to be known before more is built.
- The plausibility rule needs real sizes, so a small Firecrawl scrape for the pilot's objects comes first. It
  waits for the participant's go.

## 2026-12-01. Spec v0 approved, with two changes

- `mass_kg` is not in the model's output. The compiler derives mass from volume at 400 kg per cubic metre,
  clamped to 5 g to 500 g (`scenespec/compile.py`). The density is our constant, not a sourced value.
- "On" keeps the solid-block reading for the pilot. First v1 item: a lid resting on an open rim.
- Fields, units and bounds are in `scenespec/spec.py`.

## 2026-12-01. Unsupported tasks are refused, never rewritten

- A label whose object starts in or on another thing ("remove the stick from the pot ... put it in the pot on the
  right") is outside scope v0, which starts every object on the table. The parser now rejects these with the
  reason `object_starts_on_or_in_something`.
- Every label read as pick and place but outside scope is listed with its reason in
  `scenespec/data/unsupported_v0.jsonl`. `require_supported` raises for them, and the template baseline calls it.
- Cost: in-scope labels fell from 5,681 to 4,883.

## 2026-12-01. Gripper width against real sizes (proposal, waiting for the participant)

- Conflict: the gripper closes on at most about 0.075 m, and the plausibility rule wants real sizes.
- Estimate, by Claude from general knowledge, not measured (`scenespec/data/grasp_width_estimate_v0.json`): of
  276 object names, 60 are clearly too wide (310 labels, 6 percent: bowl, book, plate, pot, ...), 58 span the
  limit (2,113 labels, 43 percent: lid, toy, bottle, cup, ball, ...), 129 are graspable (2,390 labels), 29 are
  parser noise (70 labels).
- Proposed rule: keep a task only when the reference says a real instance can be grasped lying at rest, meaning
  the low end of its middle dimension is at most 0.075 m. The smallest dimension is not enough: a plate is thin
  but lies flat, so a top-down grasp meets its full diameter.
- The pilot runs without this filter. The checker's `graspable_width` check applies to every spec either way.

## 2026-12-01. Firecrawl key handling

- The key is in `halo-private/.env` (gitignored, mode 600). The scraper calls the REST API directly, so the
  dataset-building code is in the repo. The MCP server was not installed.
- The key was pasted into the chat, so it is in the session log. It must be redacted from the trajectories
  before they are submitted, and is best rotated after the competition.

## 2026-12-01. Middle-dimension rule approved; bounds and assumptions

- A task is supported only when its object can be grasped lying at rest: the low end of the reference's middle
  dimension is at most 0.075 m. Implemented as `unsupported_reason` in `scenespec/geometry.py`. Unsupported
  tasks are reported and are neither a pass nor a fail for any method.
- The 58 names that span the limit can only be settled with scraped sizes. Only the pilot's names have
  references today, so the rule is applied to the pilot and not yet to the full split.
- Target height limit raised from 0.12 m to 0.30 m. Real bottles and flasks are taller than 0.12 m.
- Object minimum stays 0.005 m. A task whose object is thinner than that (the 2 mm craft stick) is unsupported
  until stage 4 shows the gripper can pick such a thing.
- Assumption, not a sourced value: the compiler gives every object a density of 400 kg per cubic metre.
- A task with no size reference for its object or target is unsupported as well, so a missing reference can never
  look like a method's failure.

## 2026-12-01. Order: base Gemma on the pilot before cylinders and the controller

- Base Gemma's 20 pilot outputs are scored on stages 1 and 2 before anything else is built. If base Gemma already
  passes most of stage 2, fine-tuning has little to add and the tasks must get harder.
- The inference script is drafted and waits for the participant's go.

## 2026-12-01. Checker pool quality rules

- Each name needs at least three independent sources (web domains). The reference is a range, not a value.
  Outliers are dropped. A name with fewer than three sources, or fewer than two for any of its three dimensions,
  is `low_confidence` and is excluded from the headline number.
- The participant reviews `scenespec/data/sizes_v1_review.csv` by hand. Their corrections become the reference.
  Until then `sizes_v1` is a draft and no result depends on it.
- The circularity rule stays as it is. Where it removes a name's teacher sources, that is reported, not relaxed.
- Scope of the scrape: names with 10 or more labels, not all 276.

## 2026-12-01. Teacher gets no size hints; lid is out of v0; lookup baseline changes

- The teacher model writes specs with no size hints from any scrape. The circularity rule is then satisfied
  without a teacher pool, and the remaining teacher-pool searches are skipped. `sizes_teacher_v1.json` and
  `sizes_teacher_pilot_v0.json` are not used for training.
- "lid" is excluded from v0 as an object, with the reason `lid_needs_open_rim`: a lid goes on an open rim, which
  v0 cannot build, and the size sources mix small stoppers with pot lids. Cost: 472 labels. In scope is now 4,411
  labels (train 2,763; 54 held-out objects; 21 held-out pairs).
- The lookup baseline will be a training-set lookup: per object name in the training split, the median of the
  verified spec values; unseen names fall back to the template default. It replaces the scraped-table lookup once
  verified training specs exist.
- The gripper rule is not applied to the full split until the participant returns `sizes_v1_review.csv`.
- Order: teacher on the pilot, then about 200 training specs and a 50-step SFT smoke test, then cylinders,
  capsules and the stage 4 controller (unless a teammate takes those in parallel).

## 2026-12-01. Held-out test set frozen; the pilot is the development set

- `scenespec/data/test_v0.jsonl`: 300 tasks, frozen. 130 from the unseen-object bucket (38 object names), 90 from
  the unseen-pair bucket, 80 from the seen-object eval bucket. One task per task group, at most 12 per object
  name (6 for seen objects). The pilot and the 200-task training sample are excluded. No test label is in the
  train bucket. SHA-256 of the file: `03c19164af0d2ce31ca5e574ec16163e51d34d5a57110aa038ef9731636658fe`.
- Rule: the test set is never used for prompt tuning, teacher selection or reference fixes. The builder refuses
  to overwrite the file. The 14 scored pilot tasks are the development set.
- Consequence to handle: many test objects have fewer than 10 labels and so no size reference yet. Their
  references must be scraped and reviewed without looking at any model's test outputs.
- No more teacher data is generated until the size review is back. Then every saved output (template, lookup,
  base Gemma, both teachers) is rescored against the corrected references with no new API calls.

## 2026-12-01. The full checker can run in the stock Halo image without installing anything

- Tested on a Modal CPU container on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with nothing added
  (Python 3.12.3, numpy 2.4.6, absl 2.4.0 and scipy 1.17.1 already present; no mujoco).
- `scenespec/bootstrap.py` downloads pinned wheels from PyPI into a temp folder, checks each against the SHA-256
  PyPI publishes, unpacks them and adds the folder to `sys.path`. It fetched mujoco 3.17.0 (cp312 manylinux,
  26.7 MB), etils 1.15.0, glfw 2.11.0, PyOpenGL 3.1.10 and websockets 17.4. Nothing is installed into the
  interpreter. `pyproject.toml` and `uv.lock` are unchanged.
- It also downloads the 71 Menagerie files the scene needs (35.6 MB) from GitHub at commit `370c4396`. The list is
  `scenespec/sim/menagerie_files.txt`.
- Measured: wheels 1.8 s, Menagerie 2.1 s, stages 1 to 3 on one reference scene 0.28 s, all checks passed. No
  import was missing after the bootstrap.
- Decision: the scorer takes `--bootstrap_mujoco`. With the flag it bootstraps and runs stage 3; if the bootstrap
  fails for any reason it says why on stderr, records it in the result (`stage3_note`), and scores stages 1 and
  2. Without the flag nothing is downloaded. The stage 1 and 2 path stays the fallback.
- Open questions, not settled by this test:
  - Whether the judges' rerun allows downloads from PyPI and GitHub. The rules say "installs nothing" and "only
    public models and data"; a wheel unpacked into a temp folder is arguably not an install, but that is our
    reading, not a ruling. We still have no answer from the organizers.
  - The judges' machine may differ from Modal's container (network access, glibc). The fallback covers that.
  - The test ran on CPU without rendering. Stage 3 needs no rendering.

## 2026-12-01. The bootstrap flag works end to end; files are pinned by hash; Modal runs get deadlines

- `python -m scenespec.run_pilot ... --bootstrap_mujoco` was run as one command in a clean interpreter on the
  stock Halo image (Modal CPU): it bootstrapped MuJoCo 3.17.0 in 2.1 s and scored the template on the pilot with
  stage 3 (14 scored, stage 2: 3, stage 3: 3). The whole command took 6.9 s.
- The fallback was run too, on the Mac, where the Linux wheels cannot load: the scorer printed the reason,
  recorded it in `stage3_note` and scored stages 1 and 2.
- Every file the bootstrap downloads is now pinned by SHA-256 in `scenespec/sim/bootstrap_manifest.json` (5
  wheels for CPython 3.12 on Linux x86_64, 71 Menagerie files at commit `370c4396`). A file is used only when its
  digest matches, whichever source served it. On any other Python the bootstrap refuses and the scorer falls
  back.
- From now on every Modal run, CPU ones included, gets a cost estimate before it starts. Every Modal function
  has `retries=0` and a timeout, and every local entrypoint waits with a deadline (`spawn().get(timeout=...)`),
  so a container that cannot start is not restarted for minutes.

## 2026-12-01. Design: a HuggingFace mirror for the bootstrap files (not published)

- What goes in our public HuggingFace dataset repo at submission, under `bootstrap/`:
  - `wheels/`: the 5 pinned wheels (31 MB): mujoco 3.17.0 (Apache-2.0), etils 1.15.0 (Apache-2.0), glfw 2.11.0
    (MIT; it bundles the GLFW library, zlib licence), PyOpenGL 3.1.10 (BSD), websockets 17.4 (BSD-3-Clause).
    Licences as PyPI lists them on 2026-12-01; each wheel's own licence file is to be checked before upload.
  - `mujoco_menagerie/`: the 71 files at the pinned commit (36 MB), with the Panda (Apache-2.0) and Robotiq 2F-85
    (BSD-2-Clause) `LICENSE` files, which are already in the list.
  - `NOTICE`: for each file its project, version, licence, original URL and SHA-256, generated from the manifest.
- Order of sources per file: the Hub mirror at a pinned repo revision, then the original (PyPI for wheels, GitHub
  for Menagerie), then give up. Giving up on any file means stage 3 does not run and the scorer falls back to
  stages 1 and 2. The code path exists already: `MIRRORS` in `scenespec/bootstrap.py` is an empty tuple today.
- Trust: hashes live in the git repo, not on the mirror, so a changed mirror file is rejected, not run.
- No token: the repo is public by the final submission, and the judges' rerun has no tokens.
- Limits: 60 s per download. Total size 67 MB, so the bootstrap stays within seconds of the eval's few minutes.
- Not decided: the repo name, and whether the mirror sits in the dataset repo or a separate one. Nothing is
  uploaded until the participant says so.

## 2026-12-01. Reviewed size references replace the scraped ones

- `scenespec/data/sizes_v1_review.csv` now holds the participant's review (the file they supplied replaced the
  draft; the scraped columns are unchanged). The reference is the `corr_*` columns, frozen by
  `python -m scenespec.sizes.freeze_review` into `scenespec/data/sizes_v1_reviewed.json`.
- Provenance, to be stated wherever the references are described: the ranges were reviewed by the participant
  with Claude's help from general knowledge of object sizes, with the scraped sources kept alongside. They are
  not measured. The draft dataset card `scenespec/dataset_card.md` says the same.
- Rules: `corr_gripper_rule` decides support (`excluded` means unsupported in v0; blank means target only).
  `corr_confidence` low keeps a task out of the headline number; it is still scored.
- 78 names: 54 supported as objects, 16 too wide for the gripper, 4 excluded (lid, chip, band, stick), 4 target
  only. Confidence: 35 high, 26 medium, 17 low. The review marked the scraped reading usable for 29 names and
  changed the gripper rule for 14.
- Our own rule, not the participant's: how a name's ranges become a target's `half_m` and `height_m`. The height
  range says which extents are horizontal. If it is nearer the largest extent, the thing stands tall and its
  footprint is smallest x middle; otherwise middle x largest. `half_m` runs from half the smaller footprint
  extent's low end to half the larger one's high end.
- The pilot references `sizes_pilot_v0.json` and the machine-read `sizes_v1.json` are superseded and no longer
  used for scoring.

## 2026-12-01. What spec v0 cannot write, reported without loosening any reference

- No supported task is strictly impossible at stage 2: for every task some spec inside the spec's bounds passes,
  because each reference range overlaps the bounds. The search is a grid over sizes, poses and target sizes
  (`scenespec/tasks/apply_references.py`). Stages 3 and 4 may still rule tasks out.
- What is lost is the large or thin end of some ranges. A model must write the small end to pass:
  - Targets whose real half-width goes past the 0.15 m cap (supported labels using them): box 312, pot 230,
    tray 191, basket 68, pan 62, bin 36, mat 23, crate 23, dish 20, bucket 10, board 7.
  - Objects whose real length goes past 0.30 m: spatula 33, ladle 14. Hanger (14 labels) is already out as too
    wide for the gripper.
  - Objects at the 5 mm minimum: fork 66, straw 46, chopstick 11. Whether the gripper can pick them is a stage 4
    question.
  - Ball, 89 supported labels: written as a cube, since v0 has no sphere.
- These stay in scope and are listed as limitations. Decision for the participant: whether ball should wait for
  a sphere shape.

## 2026-12-01. Ball is unsupported; dev set fixed; hybrid baseline; gate

- Ball is unsupported until a sphere shape exists (`ball_needs_sphere_shape`), and no ball is written as a cube
  in released data. 103 labels. Supported labels are now 3,264 of 4,411 (2,670 headline); train 2,018.
  `split_v0` was not rebuilt, so the frozen test set is untouched; the exclusion is applied on top.
- Dev set: `scenespec/data/dev_v0.jsonl`, 182 supported tasks from the eval buckets, none in the test set: 82
  unseen-object, 60 unseen-pair, 40 seen-object. It came out under 200 because only 11 unseen object names are
  supported and each name is capped at 10 tasks. It is never trained on: the training-set builder refuses any
  label in the dev, test or pilot files.
- Hybrid baseline: the training-set lookup when the object name is in the training set, base Gemma's one try
  otherwise. The tuned model is reported next to it in every result.
- Gate (base one try at least 15 points under the teacher's best of 5 overall and 10 under on unseen objects):
  passed with 46 and 45 points, so teacher data, the SFT run and tuned scoring went ahead without a new go.
- The frozen test set has not been scored by anything and stays untouched until its references are reviewed.

## 2026-12-02. One prompt for both models in the eval

- The eval command prompts base and tuned Gemma the same way: the chat template with `enable_thinking=False`.
- Reason: the judges run one command on both models. Under the bare training-style prompt the base model
  prefixes every answer with the word "thought" and scores 0, which would make the comparison unfair to it. The
  tuned model scores the same under either prompt (74.2 and 73.1).

## 2026-12-02. Reporting rules, stage 4, and what the few-shot baseline changes

- Headline: tuned Gemma alone against base Gemma, same thinking-off prompt. Next to it, always: the few-shot base
  Gemma, "lookup, else tuned Gemma" and "lookup, else base Gemma".
- Stage 4 is reported as its own column and never alters the stage 1 to 3 numbers. For best-of-5 it asks whether
  any of the five answers passes all four stages.
- The few-shot baseline (rules spelled out, 5 verified examples, one of them a straw stood on end in a can) is
  level with the tuned model. This is recorded as the main open problem; see GEMMA_LOG.md. No claim that
  fine-tuning beats prompting is to be made from the current numbers.
- No size reference was changed after the failure analysis. Any future change needs a real-world reason and an
  entry here.
- Backup: the adapter and the exact training set are in private HuggingFace repos, uploaded on the participant's
  instruction. Nothing is public.
- The frozen test set is still untouched.
- Not done, and waiting for a decision: rebuilding the training set from answers that pass stage 4; changing the
  size tolerance; cylinders and capsules.

## 2026-12-02. Strict checker (reviewed change)

- Size tolerance is zero for every method. The references are reviewed ranges already; the earlier 20 percent on
  top let a 9 cm "marker" lie flat in a 13.8 cm "mug".
- Reviewed change to four target references, given by the participant on 2026-12-02: for narrow containers the
  opening is the inner width, not the width with a handle. Inner diameter: cup 5.5 to 9 cm, mug 7 to 9 cm, glass
  5.5 to 8.5 cm, jar 5 to 9 cm. Real-world reason: an object has to pass through the opening, and a mug's handle
  or a flared rim is not part of it. Implemented in `scenespec/sizes/freeze_review.py` (`TARGET_OPENING_CM`);
  the new reference file is `scenespec/data/sizes_v2_reviewed.json`. Object references are unchanged.
- No other reference was changed. Names where saved answers now fail only by under 10 percent are listed in
  `scenespec/results/dev_v0_strict_near_misses.json` for the participant to check; nothing was loosened for them.
- Stand-on-end check passed: three hand-written scenes with real sizes (marker in mug, spoon in glass, toothbrush
  in cup, the object standing and sticking out above the rim) pass the "in" rule and all four strict stages.

## 2026-12-02. Thin objects at stage 4

- The "12 mm limit" was two things. First, a controller timing fault: the fingers closed before the arm had
  arrived, 17 mm too high. Fixed by waiting 0.8 s before closing and 0.6 s before opening. With that, 12 mm
  pens are picked up and the 20 hand-written scenes all pass.
- Second, a limit of the simulated gripper that is not fixed: a lying rod under about 10 mm wide is not held,
  whatever the grasp height (8 mm square never; 10 mm wide needs to be at least 12 mm tall). Stood on end, the
  same rods are picked up.
- Decision, as the participant instructed: pen, pencil, straw and chopstick get no stage 4 verdict
  (`STAGE4_UNSUPPORTED_OBJECTS`). Their real ranges lie mostly under the limit, and a method must not gain a
  stage 4 pass by writing them fatter. Stage 4 rates are computed over the other tasks. Training rows for these
  four names are kept on stages 1 to 3.
- Time spent: about 30 minutes of the 2-hour cap.

## 2026-12-02. Long Modal jobs run detached

- Long GPU jobs are launched with `modal run --detach ... --no-wait`. The function writes its result to the volume
  (`/mnt/halo/results/<name>.json`) and it is collected with `modal volume get`. A dropped connection on the Mac
  no longer stops a run.

## 2026-12-02. Training set v2 comes from several proposers

- Rows are answers that pass every strict stage they can be judged on, up to 3 distinct answers per task, taken
  round robin from: the saved teacher answers, the teacher re-asked with rules and strict examples (only for
  tasks with no passing answer), few-shot base Gemma, and tuned v1. Each row records its proposer.
- `generated_with` for the manifest: `openai: gpt-6.2-sol`, `modal: google/gemma-4-26B-A4B-it`, and our own
  `gemma-sft-v1` adapter on the same base model.
- Offline GRPO with the stage reached as the reward comes after v2. Not started.
- The frozen test set is still untouched.

## 2026-12-02. Two reference ranges widened (`sizes_v3_reviewed`)

- Decided by the participant, applied to every method, with the real-world reason:
  - bowl: up to 30 cm across (was 26). Large mixing and serving bowls are 28 to 30. As a target its half-width
    range is now 0.05 to 0.15 m.
  - spoon: width up to 6 cm (was 4.6). The range already allows serving spoons up to 25 cm long, and their bowls
    are 5 to 6 wide.
- The changes are in `REVIEWED_CHANGES_CM` in `scenespec/sizes/freeze_review.py`; the reviewed CSV keeps the
  earlier values. New reference file: `scenespec/data/sizes_v3_reviewed.json`. Nothing else differs from v2.
- Toothbrush, egg, case and jar are not changed. Their written values were shown to the participant first.
- Everything was rescored (GEMMA_LOG.md). The training set was not rebuilt.

## 2026-12-02. Thin-object training rows stay, labelled

- The 616 pen, pencil, straw and chopstick rows stay in `sft_v2`. `sft_v2_verified.jsonl` marks them
  `checked_stages: "1-3"`; the other 4,449 rows are `"1-4"`. The training file `sft_v2.jsonl` is unchanged
  (SHA-256 67fc93fb...3be7).

## 2026-12-02. The single eval command

- `python -m scenespec.eval --data <tasks.jsonl> --seed <n> --bootstrap_mujoco [--adapter <folder or Hub id>]`.
  Without `--adapter` it scores base Gemma. One greedy answer per task, chat template with thinking off for both.
- Metric printed as one JSON line: percent of supported tasks passing stages 1 to 3, with the per-bucket rates
  and intervals. If the MuJoCo bootstrap fails it scores stages 1 and 2 and says so in the same line.
- Greedy decoding does not depend on the seed, so three seeds give the same score. The seed is set and printed.
- It refuses the frozen test file (by SHA-256) unless `--frozen_test_ok` is given. That flag has not been used.
- Checked without a GPU: with `--answers` it scores saved answers and reproduces tuned v2 at 73.1 percent and
  base at 29.7 (stages 1 and 2 only on the Mac, where the Linux wheels cannot load).
- Not yet run on a GPU. `scenespec/cloud/eval_gpu.py` runs the exact command in the stock Halo image with the
  Hub switched off; it waits for the participant's go.

## 2026-12-02. Blind test review frozen, test set still not scored

- The participant returned `sizes_test_v0_review.csv`, reviewed blind (no test output exists). Its `corr_*`
  columns are frozen into `scenespec/data/sizes_v3_test_reviewed.json`: the dev reference plus 28 searched names,
  each with its `evidence` mark (sources, one_source, reviewer_only). The 23 not-searched names stay excluded.
- The dev reference file does not contain these names, so dev scores and training-task selection do not change.
- Test results will be reported with and without the reviewer_only names (ring, bolt, bear, radish, teaspoon).
- Only task sentences were read to count scorable tasks. No model has been run on the test set.

## 2026-12-02. A range changes only on published evidence

- Rule from the participant: a reference range changes only when a published size shows it is wrong, never
  because a method fails on it. Toothbrush, egg, case and jar stay as they are.

## 2026-12-02. Rule for new training names (logged before any search)

The participant asked for a fixed rule, not names I write myself. The rule, as coded in
`scenespec/tasks/build_name_pool.py`, output `scenespec/data/name_pool_v3.json`:

1. Sources in order. First, object names of in-scope train-bucket labels that have no size reference, ranked by
   label count. Second, object names from all other DROID task strings, found by a rough parse (a verb, an
   article, a phrase, then a preposition; the phrase's last word is the name), ranked by episode count, at least
   2 episodes, and kept only if the name is a category word of LVIS v1 (to filter parse debris). Third, only if
   the first two give fewer than 150: YCB object names in list order, then LVIS "frequent" categories in id order.
2. Dropped: any name with a size reference already; every object name of the dev and test sets and every held-out
   object name of the split; any plural of one of those, or any name that ends with one (so "saltcellar" and
   "pillowcase" go, and so does "pineapple", which ends with "apple"); names the parser already rules out
   (vague, deformable, fixture, not a thing, plural); and a written list of words that are not one nameable
   thing (shapes, categories, materials, colours, parse debris), `NOT_ONE_THING` in the script.
3. The search phrase for a name is its most common DROID phrase with colour, size and material words removed.
4. Result: 157 names, 74 from train labels and 83 from other DROID strings. That is over 150, so the YCB and LVIS
   lists add no names. The LVIS list was fetched from the detectron2 repository and the YCB list from the YCB
   benchmarks site; both are kept outside the repo, with their SHA-256 in NOTES.md.
5. Known weakness, for the review: the second source still holds names that are not graspable things (button,
   knob, sweatshirt, piano, man, dog). They are searched like the rest and the participant drops them in review.
6. Sentences: real DROID sentences first; a name with fewer than 10 gets more by swapping it into real training
   sentences, marked synthetic. Rows and training wait for a new go after the review.
7. Held-out second dev set: 25 of the reviewed new names, drawn at random with a logged seed after the review,
   at least 75 tasks, never in training in any form.
8. v3 training file: about 60 rows per object name at most, keeping task and target variety; a new name with
   fewer than 8 verified rows is dropped and logged; same LoRA settings as v2. No GRPO until v3 is scored.

## 2026-12-02. Low-confidence test names settled from input sentences only

- Settled by the participant from the test task sentences alone, before any test scoring. No test output exists.
  Coded in `TEST_SETTLED` and `TEST_TASK_OVERRIDES` in `scenespec/sizes/freeze_review.py`; the reviewed CSV is
  not edited. Sizes are smallest, middle, largest in cm.
  - ring: toy stacking ring, medium confidence. Stays 1.5 to 3.5, 4 to 11, 4 to 11.
  - "put the silver ring on the clear bowl" stays low confidence (out of the headline).
  - "put the light green ring on the orange rod" is unsupported: a rod is not a container or a surface.
  - bread: plastic toy bread, medium. 1.2 to 6, 4 to 10, 6 to 16.
  - bulb: garlic bulb, high. 3 to 6.5, 3.5 to 7, 4 to 7.5.
  - nut: metal hex nut, medium. 0.5 to 2, 1 to 3.6, 1.1 to 4.2.
  - roll: paper towel roll, stays too wide for the gripper. keychain, broccoli and bear stay low.
- Nut and stage 4, checked on the Mac with four hand-written scenes: 20 x 18 x 8 mm, 26 x 22 x 12 mm and
  42 x 36 x 20 mm nuts are picked and placed; only the smallest (11 x 10 x 5 mm) is not lifted. Most of the range
  works, so nut keeps its stage 4 verdict. This used no test task and no model output.
- Counts after this (inputs only): 229 of 300 scorable (seen object 56, unseen object 89, unseen pair 84);
  headline 194 (46, 71, 77); without reviewer_only names 215 scorable and 182 headline.

## 2026-12-02. Test-set comparison against the better few-shot prompt

- On the test set both few-shot prompts (earlier examples and strict examples) are scored, and the headline
  compares the tuned model against the better of the two.

## 2026-12-02. Eval command verified live

- Run on one H200 in the stock Halo image with the Hub switched off and nothing installed. Base: 29.7 percent,
  217 s. Tuned v2: 73.1 percent, 277 s. All 182 answers of each run are text-identical to the saved answers, so
  no task changed. MuJoCo bootstrapped in 1.3 to 1.4 s; stages 1 to 3.

## 2026-12-02. Changes to the widening after the first review file

- Hold out 15 names, not 25, drawn with a logged seed from all DROID names that pass the participant's review.
  Each is topped up to 5 tasks with swapped sentences. Real and synthetic tasks are reported apart, and results
  with and without reviewer_only names.
- Training takes every other name that passes the review, whatever its evidence level; the level stays on every row.
- The 40 unsearched names stay in the review file; the participant fills or drops them. No more Firecrawl for them.
- The copied-size rate is dropped. In its place: per unseen name, the written sizes next to the nearest training
  name's sizes and the reference range (`scenespec/analysis/written_sizes.py`), for v2 now and v3 later.
- OpenAI has no cap; an estimate is still given before each paid step and the spend after. Modal stays capped.
- Cost accounting fault: my token tally counted cached input tokens at the full price. The dashboard read 43.42
  dollars at 11:30 CST where my tally said about 64. The teacher and reader scripts now count cached tokens at a
  tenth of the input price (an assumption until checked against the dashboard). The dashboard is the truth.

## 2026-12-02. YCB names (training only)

- Every row of Table II of arXiv:1502.03143, copied as printed into `scenespec/data/ycb_table2.json` (73 rows,
  each size string checked to be in the PDF's text). A row's name is the last word of its object name, singular.
- Kept for review if the name has no reference, is not in name_pool_v3 and survives the exclusion rule of the
  name pool. Result: 8 names (turner, skillet, padlock, clamp, drill, marble, test, airplane). Review file:
  `scenespec/data/sizes_names_v3_ycb_review.csv`, which also lists the 38 dropped names with the reason.

## 2026-12-02. Rule for LVIS names (logged before the list is built; training only)

1. Candidates: LVIS v1 categories whose `name` is a single word (no underscore, no bracketed sense).
2. The exclusion rule of the name pool applies (has a reference; dev, test or held-out name, its plural or a
   compound ending in it; parser classes; the not-one-thing list), and names already in name_pool_v3 or the YCB
   file are dropped.
3. `gpt-6.2-sol` is asked, with the LVIS definition of each name, whether a typical one is a single solid object
   and what its smallest, middle and largest size is in cm. A name is kept only if sol says it is a single solid
   object and the middle of its guessed middle-size range is at most 7.5 cm. Sol's sizes go into the review file as
   a hint column marked as a guess. They are never a reference.
4. Firecrawl, as the participant added: one plain search per kept name, in LVIS order of frequency class
   (frequent, common, rare) then id; a second search only when the first gives no page with three sizes; cap
   2,000 credits. Pages are read by the quote-checked reader. Quotes and source counts go in the review file.
5. Review file: `scenespec/data/sizes_names_v3_lvis_review.csv`. If the reviewed file is in the repo before the
   v3 rows are final, these names join v3; if not, they wait for v4.

## 2026-12-02. Review of the new names taken in

- The participant's three reviewed files are kept as delivered (`sizes_names_v3_reviewed.csv`,
  `sizes_names_v3_lvis_reviewed.csv`, `sizes_names_v3_ycb_reviewed.csv`). Their `corr_*` columns and the new
  `corr_phrase` were merged by name into my review files. Frozen into
  `scenespec/data/sizes_v3_names_reviewed.json`: the dev reference plus 125 supported object names (66 DROID,
  57 LVIS, 2 YCB; 102 high or medium confidence, 23 low). Rows marked too wide or excluded carry no ranges and
  are not in v3. `sizes_v3_reviewed.json`, which scores the 182-task dev set, is unchanged.
- `corr_evidence`: "sources" means two or more pages support the range, counting partial sizes; "one_source";
  "reviewer_only"; and "ycb_published" for sizes printed in YCB Table II.
- Review exclusions: seven names excluded by the participant as the same object as a dev or test name: dice,
  teddy, garlic, maize, scooper, keyholder, sunglasses.
- Exclusion rule fixed: a name ending in the plural of a dev or test name is now dropped ("sunglasses" ends with
  "glasses"). Rechecked on all three lists: it newly drops sunglasses and nothing else.
- Swapped sentences use `corr_phrase`: where it differs from the name, two of every three swaps write the phrase
  and the third the bare name. A phrase the task parser cannot read (one with "of": bar of soap, bottle of oil,
  bottle of milk, bottle of honey) falls back to the bare name. Peeler is never written "potato peeler" and milk
  never with "carton".

## 2026-12-02. Second dev set: the held-out draw

- Pool: DROID names that are supported with high or medium confidence, minus eleven names whose same-object
  partner stays in training (burger, hamburger, torch, flashlight, lock, lego, bung, stopper, capsule, coke, tong).
- Draw: 15 names with Python's `random.Random(20261202).sample` over the pool sorted by name. Seed 20261202.
- The drawn names never enter training in any form: no rows, no few-shot example, no lookup entry.
- Each drawn name gets 5 tasks: its real DROID sentences first, then swapped sentences, marked synthetic.
- Low confidence names go to training only.
- Left out after the draw: the LVIS name "Sharpie". The task parser reads "sharpie" as marker, a name already in
  training, so a task with it would be a marker task. "iPod" is kept as "ipod", since labels are lower case.
  124 new names remain: 15 held out, 109 for training.

## 2026-12-02. Organizers' competition branch merged (db5cca3f)

- Files we use did change between our base (e4048dd7) and db5cca3f: `scripts/training/sft.py`,
  `halo/models/peft_targets.py`, `halo/model_loading/parallel/peft_setup.py`, `halo/data/chat_render.py`,
  `halo/data/completion_spans.py`, `halo/entrypoints/data_setup.py`. No Gemma config, no image tag and no
  submission schema change. 192 files in all, most of them Muse support, benchmarks, docs and tests.
- So, as the participant decided: merged on a test branch and ran the eval command once on base and on tuned v2.
  Base 29.7 percent, v2 73.1 percent, and all 182 answers of each run are identical to the runs before the merge.
- Then merged into `work` (no conflict) and wrote `base_commit: db5cca3f2f529557a50dc9c76d116469dfbbdb32` into
  `competition/submission.yaml`. No other manifest field changed.
- Limit of that test: the eval command loads the model with transformers and peft from the image and uses no Halo
  training code, so it shows the merge did not disturb our eval path. It does not exercise the changed trainer.
  Training runs inside the organizers' image, whose tag did not change; v3 will be the first run after the merge.

## 2026-12-02. Training set v3 built; training waits for a go

- Rows for the new names follow the v2 recipe: teacher (8 answers per task), teacher re-asked with the rules for
  every task with no pass, then few-shot base Gemma and tuned v2 (in place of tuned v1) on the tasks still
  without a pass. Running the Gemma proposers after the re-ask, not beside it, kept the GPU work to 181 tasks.
- `sft_v3` = the v2 rows plus the new rows, capped at 60 rows per object name with task and target variety kept,
  each row labelled with the evidence level and confidence of its object's reference.
- Dropped for fewer than 8 verified rows: clamp (6 rows).
- The 15 held-out names have no training row; the builder stops if one does. The dev, test, pilot and second dev
  sentences are checked not to be training sentences.
- The teacher script saves nothing until it ends, and the Mac slept during the run, which stretched it to
  103 minutes. Long local runs are now started under `caffeinate`.

## 2026-12-02. Before training v3: exclusion against held-out names, and the code checks

- The exclusion rule was applied against the 15 held-out names over all 147 training names: it drops highlighter
  (ends with the held-out name lighter) and nothing else. v3 has 146 names and 4,316 rows.
- Not dropped, for the participant to judge: the held-out name microphone ends with the training name phone. The
  rule runs the other way (a training name ending with a held-out name), so phone stays in training.
- What the merge changed in the three areas, and whether our Gemma run goes through it:
  - SFT script: the checkpoint probe is passed on as a pair, so the data setup can refuse image rows for model
    families that cannot train on them. Our run is text only; same path, same result.
  - LoRA target setup: a new check raises when a target is hidden under the context-parallel attention wrapper.
    We do not use context parallelism; the list of adapted modules is built as before.
  - Data rendering: a new probe finds a "segment closer" token for models whose turn is written in segments
    (Muse Glimmer), so such a turn trains whole. For Gemma the probe returns None and the labels are the same.
- And in any case the training run uses the Halo inside the image, which is the pre-merge code (file hashes
  checked). The control the participant asked for was therefore not needed: rendering and counts are identical.

## 2026-12-02. v3 goes forward; evening plan

- v3 is the model carried forward.
- Phone stays in training. A phone's size fails the microphone range, so it cannot help on the held-out name.
- No more names. No GRPO and no test scoring tonight. The test set is scored once, at the end.
- Scoring runs generate one greedy answer only. The sampled answer is off unless the participant asks for it
  (`--samples` now defaults to 0 in `scenespec/cloud/gemma_infer.py`): it doubled the cost of the v3 scoring run.
- Size-hint idea, check only: the base model, adapter off, says how big the object of the task sentence is; the
  tuned model then gets the sentence plus that hint. No reference size is used at inference. The gate was met
  (few-shot's object-size rate is 11.5 points above v3's on the 26 unseen names), so hints were generated and
  measured. Nothing was trained. A v4 run needs a new go.
- OpenRouter lists `google/gemma-4-26b-a4b-it`, but there is no OpenRouter key in this project and a hosted copy
  may not be our pinned revision, so the hints were generated on Modal with the same weights the eval loads.

## 2026-12-02. v4: two-pass with a size hint

- The hint question was revised once: one line of context (a small household item or toy on a table, a gripper
  that opens 7.5 cm, animals and vehicles are toys), nothing about any single object, no reference size. Chosen
  over the plain question by the in-range rate on the 150 training tasks alone (68.0 against 59.3); on the unseen
  tasks it is lower (74.5 against 77.7), and that was not used for the choice.
- v4 is all v3 rows with the hint line added and the answers unchanged, wrong hints kept; same settings as v3.
- Result: v4 does not beat v3 on either dev set, so v3 stays the model carried forward.
- Still to do when the Modal credit lands, as the participant asked: the few-shot prompt with the same hint, so
  any gain from hints is not credited to fine-tuning alone.
- A fallback launcher for one eval run on Hugging Face Jobs is written, `scenespec/cloud/hf_job_eval.py`. It only
  prints the command. It has not been launched, and one point is unchecked: whether the bucket that `hf jobs run`
  uploads a local folder to is private.

## 2026-12-02, evening. Selection among samples; writeup draft; Hugging Face Jobs on hold

- v3 stays the model. No new hint training and no few-shot-with-hint run for now.
- Selection among sampled answers was simulated on saved answers (GEMMA_LOG.md). It passed the participant's
  gate (5 points or more on unseen objects over greedy), so a plan for a real run is written below. Not launched.
- Plan for the real run, v3 with 8 samples on both dev sets:
  1. One detached H200 run of `scenespec/cloud/gemma_infer.py` with the v3 adapter on the 257 tasks of
     `dev_v0_plus_dev2_v0.jsonl`: 1 greedy and 8 sampled answers per task, temperature 0.8, seed 0.
  2. Everything else from saved files and on the Mac: the context hints (already saved for all 257 tasks), the
     reference-free filter with the local MuJoCo, the pick, the full checker.
  3. Fixed before the run: the estimate is the context hint alone. It needs one extra base-model pass and no
     few-shot pass, so it fits the two-pass eval command; the median version would need a third pass.
  4. Report: greedy, filter alone, hint pick and the 9-answer ceiling, on the dev set and the second dev set, with
     the per-bucket table.
  5. Cost: the v3 run with 1 sample took 651 s for 257 tasks. With 8 samples per prompt I expect 900 to 1,300 s,
     so 1.80 to 2.60 dollars at the rate Modal has charged. Estimated balance is about 2.80, so this waits for
     the 200-dollar credit or an explicit go.
  6. If it holds, the eval command gets a third mode (sample k, filter, pick by hint). Its score then depends
     on the seed, so the three seeds of the judges' rerun would differ; the manifest must say so.
- Writeup: the organizers' rules make `competition/SUBMISSION.md` a one-page description that repeats no number
  the manifest does not hold, and the manifest holds no result yet. So the draft with the dev tables is in
  `competition/WRITEUP_DRAFT.md`, and SUBMISSION.md got only the words for "What changed and why" and "Limits".
  The participant asked for the draft in SUBMISSION.md; this split is my reading of the rules and is theirs to undo.
- Hugging Face Jobs: nothing is launched there until the upload bucket is known to be private. The idea stays
  private until submission.

## 2026-12-02, evening. Sample, filter and pick: real run on v3

- Run as the participant set it: 1 greedy and 5 sampled answers on both dev sets, estimate fixed beforehand as
  the context hint alone, pick A on every task and pick B only on names outside training.
- Result: a gain on the 182-task dev set and a loss on the second dev set; pooled over the 26 unseen names, 3 tasks
  gained. The filter alone gains 3 tasks and loses none.
- The eval command's default is unchanged. If this becomes the method, the manifest will say the score depends
  on the seed.
- The writeup split stays: SUBMISSION.md one page with no numbers, the tables in WRITEUP_DRAFT.md.
- For tomorrow, once the credit lands, not launched: the same sample, filter and pick on the few-shot prompt, so
  the comparison is fair. Estimated cost: the few-shot prompt runs at batch 4 and took 949 s of generation for
  182 tasks with 6 answers, so 257 tasks need about 1,400 s, about 2.80 to 3.20 dollars.

## 2026-12-02. End-game rules

- The pick among sampled answers is not the method. v3 with one greedy answer stays the method and the eval
  command's default stays as it is. The few-shot sample, filter and pick run is skipped.
- The final model is chosen on the two dev sets pooled: 257 tasks, one try, stages 1 to 3. On a tie, the simpler
  method wins.
- The test set is scored once, at the end, for: base Gemma, both few-shot prompts, tuned v2, the final model, the
  teacher, the lookup, and the lookup hybrids.
- The headline is the headline tasks (no low-confidence reference). The unseen-object bucket is reported with
  and without reviewer_only names.
- No reference changes from here on, except by the published-evidence rule.
- Hugging Face Jobs is cleared for use under the rules in `project_logs/HUGGINGFACE_LOG.md`. Modal is left alone
  for now.

## 2026-12-02, late. Inference variants tested; nothing becomes the method yet

- Rules the participant set for all of them: no reference sizes at inference, every rule fixed before scoring,
  no tuning on the dev results, and nothing becomes the method without the participant's decision.
- Tested: splice (few-shot size into v3's scene), consensus of v3's six candidates, v3 with the few-shot prompt in
  front, and v3 at adapter strength 0.75 and 0.5. Results in GEMMA_LOG.md.
- Consensus rule as fixed before scoring: among candidates passing the reference-free filter, the smallest mean of
  the worst-case log ratio to the other passing candidates; ties to the earlier candidate.
- A Hugging Face token was given by the participant and is kept in the ignored `.env` file only.

## 2026-12-02, late. Adoption rule for wrappers and strength settings (written before the next test)

- Splice B is not the method. It loses on the second dev set, and that set is the better guide to the test: its
  names were drawn at random after everything was built.
- Adoption rule: a wrapper or a strength setting becomes a candidate only if it beats v3 on the unseen objects of
  the first dev set, on the second dev set, and on the pooled 257 tasks. Otherwise v3 as trained stays.
- If strength 0.75 wins, the released adapter would be v3 with its LoRA update scaled by 0.75, saved as an
  adapter, so the method stays one pass. A saved, scaled adapter must reproduce the strength 0.75 answers.
- One last free test is allowed, the median splice. After it, no more inference variants.

## 2026-12-02, late. Outcome of the inference variants

- By the adoption rule, no variant is a candidate. Median splice: beats v3 on the first dev set's unseen objects and
  on the pooled 257, ties on the second dev set. Strength 0.75: beats v3 on both unseen sets, loses on the pooled
  257. Splice B and hint splice lose on the second dev set. Consensus and the hint pick lose on the second dev set.
- v3 as trained, one greedy answer, stays the method. No more inference variants.

## 2026-12-02, night. Better data: the new direction

- v3 as trained is the method for now. Median splice is not adopted. On the test set it is scored once as a
  labelled extra row, not as the method.
- New direction from the participant: the median of several size estimates is right far more often than any one
  of them, so use it to label many more object names without a manual review, and train on them.
- Labeler check (GEMMA_LOG.md): on the 26 unseen names the median of four estimates is inside the reviewed range
  on 93.0 percent of tasks; agreement of 3 of 4 within 25 percent is inside on 95.7 percent and covers 44.6
  percent. The rule and tolerance were to be chosen on the training names only; that could not be done without
  a GPU run, so no rule is chosen yet.
- Name pool for v5, rule as coded in `scenespec/tasks/build_name_pool_v5.py`: candidates from all LVIS categories,
  the Open Images boxable classes, DROID task strings and WordNet 3.1 nouns under artifact and food; a candidate's
  name is its head noun; the v3 exclusion rule against every dev, second-dev, test and held-out name with plurals
  and compounds; names already reviewed for v3 stay out; then the sol filter (a single solid object, guessed
  middle size at most 7.5 cm). Result: 6197 candidates judged, 933 kept
  (WordNet 861, DROID 49, LVIS 19, Open Images 4). Short of the 1,500 aimed for.
  File `scenespec/data/name_pool_v5.json`. Nothing further is launched.
- Row balance for v5: the run with no cap on the old names is level or ahead of v3 in every bucket, so the old
  names' rows should be kept in full.

## 2026-12-02, night. v3u is the model going forward

- v3u = v3's data with every old-name row kept (7,767 rows), same settings. Under the end-game rule it replaces
  v3: 196 against 190 on the pooled 257 dev tasks, one try, stages 1 to 3. v5 keeps the old names' rows in full.
- Backup: private Hub repos `Chidera123/scenespec-gemma4-26b-a4b-lora-v3u` (commit d3378a10...) and
  `Chidera123/scenespec-sft-v3u` (commit 84d36983...).
- A mistake in that backup: `hf repo create --private` is not a command of this CLI version and failed, and
  `hf upload` then created both repos with the default visibility, public. They were public from 01:59:59 UTC to
  about 02:00:12 UTC on 2026-12-03, roughly 15 seconds, then set private through the API. Both now answer 401
  without a token and show 0 downloads. What was exposed in that window: the v3u adapter, the 7,767 training rows
  and the training record. From now on a repo is created private first and its visibility checked before any upload.

## 2026-12-02, night. Labeling rule frozen

- Criterion set by the participant: among rules that label at least 70 percent of names, the highest share of
  labels inside the reviewed range; on a tie, more coverage.
- Measured on one task for each of the 146 training names, four estimates: teacher, few-shot prompt (earlier
  examples), context hint, tuned v2. `scenespec/results/labeler_rule_choice_v0.json`.

| Rule | Names labeled | Labels inside the reviewed range |
|---|---|---|
| Median of the four | 146 of 146 (100.0%) | 129 (88.4%) |
| 3 of 4 within 25% | 54 of 146 (37.0%) | 53 (98.1%) |
| 3 of 4 within 50% | 103 of 146 (70.5%) | 97 (94.2%) |

- Chosen and frozen: **at least 3 of the 4 estimates agree pairwise within 50 percent on every sorted extent; the
  label is the per-extent median of the largest agreeing group.** "Within 25 percent" labels 37.0 percent of names
  and is below the floor. The median labels every name and is inside on 88.4 percent.
- On the 107 new names alone, which v2 never trained on, the order is the same: agree-50 labels 70.1 percent with
  92.0 percent inside; the median 85.0 percent inside.
- The range of an accepted label: the participant fixed plus or minus 25 percent for the median rule only. For the
  agreement rule I use the same, label plus or minus 25 percent on each extent. This is my choice and is open to change.
- For a pooled name with three sentences: each source's estimate for the name is the per-extent median of its
  readable answers over the three sentences; the rule is then applied to the four per-name estimates.
- Auto-labeled ranges are kept apart from reviewed ranges, in their own file, and marked `auto_label`.

## 2026-12-02, night. Pool trimmed and extended

- Added the THINGS concept list (1,854 concepts, `concepts-metadata_things.tsv` from the THINGS project on OSF).
- A name is kept only if it passes the earlier sol filter, the frequency floor (among the 50,000 most frequent
  words of the OpenSubtitles 2018 English list, hermitdave/FrequencyWords `en_50k.txt`), and the second sol
  question (an everyday household, kitchen, office, food, toy or tool item a person might ask a robot to pick up,
  and not a weapon). Same exclusion rule as before. Script `scenespec/tasks/trim_name_pool_v5.py`.
- Result: 6434 candidates; 970 pass the first filter; 466 also pass the floor; 372 pass all three
  (wordnet 294, droid 39, things 19, lvis 16, open_images 4). 119 of the 372 are THINGS concepts.
  File `scenespec/data/name_pool_v5_trimmed.json`.

## 2026-12-02, late night. Hand review of the v5 auto-labels, and the v5 training set

- The participant went through all 191 auto-labels by hand against the four estimates: 95 stay, 96 go, and 25
  names with no label are added. All 216 decisions with their reasons are in
  `scenespec/data/sizes_auto_v5_review.csv`; the lists as given are in `scenespec/sizes/review_auto_v5.py`.
- Label of an added name: per-extent median of the teacher and every source that agrees with the teacher within
  50 percent on every extent. 23 of the 25 match the participant's expected label within 2 mm. Two differ:
  nacho (mine 0.575 x 4.875 x 5.75 cm, from teacher and hint; expected 0.7 x 5 x 6) and razor (mine
  2.2 x 4.2 x 14, from teacher, hint and v3u; expected 2.35 x 4.1 x 13.75). The file holds the computed labels.
- Range of a label (participant): plus or minus 25 percent, or plus or minus 3 mm where that is larger, clipped
  to the checker limits of 5 mm and 30 cm.
- Phrases: where the participant wrote "name as phrase", the phrase goes into every task sentence. The task
  parser cannot read a phrase with "of" or the head word "piece", so these sentences use the shorter wording:
  baklava, chalk, gnocchi, pepperoni, tortellini, taffy, "turkish delight", and "checker". My fallback, reported.
- Held-out check (participant): drop a name if any word of its phrase is an unseen object name of dev, dev2 or
  test or its plural, or if it is the same object under another word. The test names were read for this check
  only. I also kept the standing compound rule of the v3 pool (a word ending in a held-out name). Dropped, 5:
  matchstick (compound of stick), brioche bun (bread), pincers (a kind of pliers), wire stripper (a pliers-type
  tool, often a wire cutter), usb drive (the same small device as a dongle). The last four are my judgement.
  115 names remain.
- The auto ranges filter training rows only. They are in `sizes_auto_v5.json` and `sizes_auto_v5_filter.json`
  (the same object ranges with the reviewed target ranges) and are never a reference for dev, dev2 or test.
- Rows (participant): 10 swapped sentences per name, 8 teacher answers per task, a re-ask with the checker's
  rules where no answer passes, then the few-shot prompt and v3u on tasks still without a pass. A row is kept
  when it passes stages 1 to 3 with the auto range as the object's size reference; whether it also passed
  stage 4 is recorded on the row. At most 3 rows per task and 60 per name. No minimum number of rows per name.
- v5 data: every v3u row plus the new rows. Same settings as v3u.

## 2026-12-02, late night. Label rule for the second pool (v6)

- Free check on saved answers, `scenespec/analysis/label_rules.py`, result `scenespec/results/label_rules_v0.json`.
  Per name, each source's estimate is its median over the name's tasks.

| Rule | 146 training names: labeled | inside | 26 held-out unseen names: labeled | inside |
|---|---|---|---|---|
| 3 of 4 within 50% (current) | 103 (70.5%) | 97 (94.2%) | 24 (92.3%) | 24 (100.0%) |
| 3 of 4 with the teacher in the group | 92 (63.0%) | 91 (98.9%) | 21 (80.8%) | 21 (100.0%) |
| Teacher plus at least one other source | 127 (87.0%) | 119 (93.7%) | 24 (92.3%) | 22 (91.7%) |
| Teacher alone, for comparison | 145 (99.3%) | 130 (89.7%) | 26 (100.0%) | 23 (88.5%) |

- The participant's rule: use "teacher plus at least one other source" if it is at 90 percent or more inside on
  the 26 held-out names, otherwise "3 of 4 with the teacher in the group". It is at 91.7 percent (22 of 24; fork
  and glass are outside), so **the v6 rule is the teacher plus at least one other source within 50 percent; the
  label is the per-extent median of the teacher and the sources that agree with it.** The margin is one name.
- Candidates (participant): names that passed the first filter of the v5 pool and were cut by the frequency
  floor, and two-word names from THINGS, LVIS and Open Images whose last word is not a training name (v3u names
  and the 115 v5 names). Every source gets the name with its definition: the task's "Object to move" line reads
  "<phrase> (<definition>)". Open Images has no definitions; WordNet's first noun sense of the phrase is used and
  the phrase is dropped when WordNet lacks it.
- Sense question to the teacher, with the definition (participant's wording): "Could a person say pick up the X
  and mean one solid object that fits in one hand?", false for a part fixed to something bigger, a substance or
  loose food, a dish, a class of things, a word that mostly means something else, a weapon or an adult item.
- Held-out check as for v5. Same-object drops by my judgement, 15: nicad, grissino, crescent roll, zwieback,
  gherkin, cocozelle, damson, greengage, plumcot, autoinjector, pencil box, phonograph record, tessera, tessella,
  edible corn. The list with reasons is in `scenespec/tasks/build_label_tasks_v6.py`.
- No rows are made from this pool until the participant has reviewed the list.

## 2026-12-03, early morning. v5 and v3u both stay; second pool parked; v6 on Gemma's own answers

- Participant: v5 does not replace v3u. Both stay as candidates; the end-game rule picks once, at the end.
- Participant: the second pool is parked. No review and no rows. More names moved the size errors around and did
  not reduce them.
- Participant: my judgement calls of the last round stand (the two labels, the eight phrases, the five held-out
  drops, the six names kept). Parsnip stays in the record: v5 wrote carrot at the parsnip label's thickness.
- Participant's reading of the answers: the tuned models copy the size of the closest training name, and the
  few-shot prompt gets those sizes right. Next run, v6: train on base Gemma's own checked answers. v6a keeps up
  to 3 passing Gemma answers per task and falls back to the v5 rows only where Gemma has none; v6b is the Gemma
  answers alone. A second seed of v5 measures how much one run moves by chance.
- My choices inside that: the 5 tasks that are the few-shot prompt's own examples get no Gemma answer (v6a keeps
  their v5 rows); no saved few-shot answers were reused, because the saved ones for training tasks used the
  strict examples and not the prompt that scored 65.9; the size reference per task is the one its v5 rows were
  filtered with.
- Outcome (GEMMA_LOG.md): pooled 257 is v3u 196, v5 198, v5 second seed 194, v6a 189, v6b 172. Sizes on unseen
  names improve a little with Gemma's own answers (116 to 118 and 124 of 157) and fit failures rise by more.
  Nothing is adopted. The two v5 seeds differ by 11 tasks on the first dev set and 7 on the second, so no
  difference between tuned versions seen so far is outside one run's noise.
- Still in force: the test set is unscored; no change to the dev, dev2 or test references; origin only.

## 2026-12-03, morning. v6 not adopted; seed noise; v3u is the tuned-alone model; wrapper rule restated

- Participant: v6a and v6b are not adopted. Both adapters are kept; v6b is used as a voter in the test below.
- Participant: seed noise, for the record. Two runs of the v5 recipe (seeds 0 and 1) differ by 11 tasks on the
  first dev set (150 and 139 of 182), 7 on the second (48 and 55 of 75) and 4 on the pooled 257 (198 and 194). No
  gap between tuned versions seen so far is outside chance.
- Participant: v3u, v5 and the second v5 seed are tied. By the tie rule the simpler one stays: **v3u is the
  tuned-alone model.**
- Participant: the three differences of the v6 generation run (5 example tasks left out, no saved few-shot
  answers reused, batch 8 and temperature 0.7) are accepted.
- **Wrapper adoption rule, restated today because one seed moves the second dev set by 7 tasks. Logged before
  any wrapper below was scored.** A wrapper becomes the method if it (1) beats v3u on the first dev set's unseen
  objects, (2) is not below v3u on the second dev set, and (3) is ahead of v3u on the pooled 257 by 8 tasks or
  more. This replaces the earlier rule (beat the model on all three). When the participant wrote it they had
  seen object-size-in-range counts for the three-way vote on the 157 unseen tasks (their count: few-shot 133,
  v3u 118, v6b 125, median of the three 138) and no pass counts.
- Test to run, offline, saved answers only, no GPU and no paid call: a three-way vote on the object size
  (few-shot prompt, v3u, v6b; per-extent median of the sorted sizes; geometric mean of two when one does not
  parse; the single one when only one parses), put into an answer largest extent to that answer's largest axis.
  A: v3u's answer with the voted size. B: A, then a check that uses no size reference (stage 1, stage 2 without
  the two size-plausibility checks, stage 3); on failure v6b's answer with the voted size, then the few-shot
  answer with the voted size, first that passes, else the plain v3u answer. C: B, voting only when the object
  name is not a training name. D: B with v5 in place of v3u.
- Outcome of the vote test (GEMMA_LOG.md, `results/size_vote_v0.json`): pooled 257 is v3u 196, A 200, B 211,
  C 214, D 213. A does not meet the rule; B, C and D do. Second dev set: v3u 51, B, C and D 52. Not adopted yet:
  the participant decides. An eval command that runs it would need a live GPU check, which has not been run.

## 2026-12-03, midday. Official entry is v3u alone; version C is an extra system result

- Participant, after reading AGENTS.md and the manifest template: the manifest has one checkpoint, one recipe,
  one training command and one dataset, so **the judged model is one adapter, v3u, and its score goes in
  `result.value`.** The organisers are not asked.
- Participant: **version C is adopted as our extra system result, not as the official entry.** C is plain v3u for
  training names; for other names it is the three-way size vote (few-shot prompt, v3u, v6b) with the
  reference-free check and the chain. It meets the adoption rule logged this morning. C over B because the vote
  only loses on training names (seen objects 36 to 33) and v3u alone is already strong there.
- C is reported as an extra measured point: in `result.points` with a clear label, in `notes` and in the writeup.
  The one eval command prints both numbers, plain v3u first. The command's default stays plain v3u.
- Caveats, on the record: C's lead on the second dev set is 1 task (52 against 51) where one seed moves that set
  by 7; 12 of the 20 tasks it helps are two names, cellar (8) and toothbrush (4); the participant had seen size
  counts for the vote on these dev tasks before setting the rule; the eval-command version has to bootstrap
  MuJoCo for the reference-free check.
- Next, in order: free checks on saved answers (main adapter swap, voter ablation, what is left); a second seed
  of v6b; the vote in `scenespec.eval` behind a flag with one live run; an overlap audit of training against
  dev, dev2 and test sentences (text only for test); a manifest draft with `final_review: false`. Hugging Face
  cap for all of it: 10 dollars. No OpenAI calls.
- Outcome of the checks on C (GEMMA_LOG.md): with v5 or the second v5 seed as main adapter C reaches 213 and 211;
  no pair of voters comes near three voters (best 204); a second seed of v6b as third voter gives 214 again; the
  live eval command with fresh generations gives 196 plain and 215 with the vote.
- Overlap audit (NOTES.md): no exact sentence overlap between the v3u or v6b training tasks and dev, dev2 or
  test. Many eval sentences share their wording with a training sentence and differ in the object name only.
  No set was changed; the participant decides.
- Manifest draft filled on the private branch with `final_review: false`; test numbers empty. The eval command
  cannot run at `base_commit`, where `scenespec/` does not exist.

## 2026-12-03, afternoon. v7: the teacher's scenes with Gemma's own object sizes

- Participant's idea: v6b showed that training on Gemma's own sizes helps sizes on unseen names (79.0 against
  73.9 percent of the 157 unseen tasks), and its scenes were worse because the scenes were Gemma's too. v7 keeps
  the scene of each v3u training row and changes only the object size.
- Build, CPU only: for each v3u row, take the few-shot greedy answer for the same task from the v6 generation. If
  its object size is inside the reference range, put it into the row in place of the row's object size, keeping
  the row's orientation (largest to largest, and so on). Run stages 1 to 3 on the new row; keep it if it passes,
  otherwise keep the original row. The five few-shot example tasks keep their original rows.
- **Rule, logged before any v7 score exists: v7 replaces v3u as the official model only if the mean of its two
  seeds beats 196 on the pooled 257 by 8 or more (mean of 204 or more) and is not below 51 on the second dev set.
  Otherwise v3u stays.**
- Two training runs with different seeds, the v3u settings; scored on dev and dev2 exactly as v3u was.
- Outcome (GEMMA_LOG.md): v7 passes 205 and 199 of the pooled 257 (mean 202) and 50 and 44 on the second dev
  set. The rule needed a mean of 204 and no less than 51 on the second dev set. **v3u stays the official model.**

## 2026-12-03, afternoon. The single model is not frozen: v8, a thinking voter, a web size table

- Participant: change of plan. Three experiments, and two rules **logged here before any score of them exists**.
- **Rule for v8:** v8 becomes the official model if, on the mean of two seeds, its self-vote beats 196 on the
  pooled 257 by 8 or more (204 or more), is not below 51 on the second dev set, and its teacher view alone is 190
  or more on the pooled 257.
- **Rule for a fourth voter:** a fourth voter is added only if the four-way vote beats the three-way vote on the
  pooled 257 by 4 or more and is not below it on the second dev set.
- Experiment 1, v8, one adapter with two views: the 7,767 v3u rows with a line "view: teacher" added to the
  prompt plus the 6,511 v6b rows with "view: self"; two seeds, the v3u settings. Scored per seed: teacher view
  alone, self view alone, and the self-vote (voters: base Gemma with the few-shot prompt, the teacher view, the
  self view; version C's rule: plain teacher view for training names, the median size with the reference-free
  check and chain for other names).
- Experiment 2: base Gemma with the few-shot prompt and thinking on as a voter, on the 157 unseen dev tasks.
- Experiment 3, step 1 only: a pilot and an estimate for a public table of real object sizes from web pages, to
  be looked up at answer time as a fourth voter. The vocabulary is chosen blind to dev, dev2 and test names.
- Housekeeping: the eval command stays as `run.command` with its note; the eval fails loud when stage 3 cannot
  load and a private mirror of the MuJoCo files is built; two extra test views are logged and their task lists
  built before the test is scored; the recipe file is launched once; `builds_on` is drafted; the writeup draft is
  updated.
- Caps: Hugging Face 18 dollars, Firecrawl 600 credits; OpenAI reported.
- **Two extra views of the test set, defined here before the test is scored.** Both are reported beside the
  headline for every method scored on test; neither replaces it. Task lists: `scenespec/data/test_views_v0.json`,
  built by `scenespec/analysis/test_views.py` from task text and object names only, against the v3u training set.
  1. No name-only twin: the 129 test tasks (56 unseen object, 44 unseen pair, 29 seen) with no training sentence
     that equals theirs once the object phrase is blanked. These are the tasks a near-duplicate check would not flag.
  2. By training rows of the object name: 0 rows (169 tasks), 1 to 20 (8), 21 to 100 (17), over 100 (106). The
     "0 rows" bucket holds the 130 unseen-object tasks and 39 tasks the day-one split calls seen or unseen pair.
- Outcomes (GEMMA_LOG.md, FIRECRAWL_LOG.md). v8: self-vote 199 and 206 (mean 202.5), second dev 48 and 49,
  teacher view 199 and 187; the rule fails on two of three conditions, so **v8 is not the official model and v3u
  stays.** Thinking voter: 140 of 157 answers did not finish in 1,536 tokens; no conclusion. Web size table,
  step 1: 517 names in the blind vocabulary; pilot coverage 72 of 146 names, 32 of the 72 inside the reviewed
  range; no fourth voter was scored, so the fourth-voter rule has not been applied.
- The eval command now stops with an error when the MuJoCo bootstrap fails, unless `--allow_no_stage3` is given.
  The bootstrap tries a HuggingFace mirror first (`Chidera123/sim-bootstrap-files`, private for now).

## 2026-12-03, afternoon. v9: advantage-conditioned training

- Participant's idea, after the recipe of the pi-star-0.6 paper (arXiv 2511.14759), which labels good and bad
  examples with a text line and asks for the good one at answer time; our checker plays the critic. We train only
  on answers that pass and discard thousands that fail; failed answers labeled as failed may teach the model where
  the range edge is.
- Positives: the 7,767 v3u rows, each prompt ending with the line "Advantage: positive". Negatives: for the same
  tasks, saved answers that failed stages 1 to 3, from the teacher and from base Gemma with the few-shot prompt;
  parsable JSON only; at most 2 per task, different failure causes where possible, near misses first; prompt line
  "Advantage: negative, " plus the first failed check.
- Two seeds, the v3u settings. Scored on dev and dev2 with "Advantage: positive"; seed 0 once more with
  "Advantage: negative, object size" as a sanity check.
- **Rule, logged before any v9 score exists: v9 becomes the official model only if the mean of its two seeds
  beats 196 on the pooled 257 by 8 or more (204 or more) and is not below 51 on the second dev set.**
- Hugging Face cap 12 dollars; no OpenAI calls.
- Outcome (GEMMA_LOG.md): v9 passes 189 and 198 of the pooled 257 (mean 193.5) and 51 and 48 on the second dev
  set. With the negative line seed 0 falls to 139, so the label is read. The rule is not met; **v3u stays.**
  Guided decoding was not built.

## 2026-12-03, evening. v8 and v9 closed; web table stopped; self-splice and the remaining checks

- Participant: v9 is closed, v3u stays the official model, no guided decoding. v8 is closed and the thinking run
  is dropped. The web size table is stopped; its pilot numbers stay in FIRECRAWL_LOG.md and go into the writeup
  as a finding (raw web sizes were inside the reviewed range for 32 of 72 names, which is why the references use
  reviewed evidence).
- `builds_on` is confirmed with two edits: the participant's own earlier rl-gym code moves to `notes`, and each
  item says whether the official model depends on it or only the experiments used it.
- **Rule for the self-splice on v3u, logged before any score of it exists.** It is the wrapper rule of this
  morning: the self-splice becomes the official entry only if it beats v3u on the first dev set's unseen objects,
  is not below v3u on the second dev set, and is ahead on the pooled 257 by 8 or more. Fixed choices: the donor is
  the same adapter at strength 0.5; its object size goes into the strength 1.0 scene rank for rank; if the spliced
  scene fails a reference-free check the strength 0.5 answer as written is tried, and if that fails too the
  strength 1.0 answer is kept; applied only to object names that are not in the v3u training list. One try.
  Part 1 (the same wrapper on saved v3 answers, CPU only) is scored first, for information.
- **Rule for voter sets, as logged this afternoon:** a set replaces the three-way vote only if it beats 214 by 4
  or more on the pooled 257 and is not below 52 on the second dev set. With an even number of voters the voted
  extent is the geometric mean of the two middle values.
- **The fresh set from 40 held-out names is scored once, at the end, for the final candidates only,** and not
  before the participant has approved its ranges.
- Caps for this block: OpenAI 1,000 dollars, Hugging Face 13 dollars, Firecrawl 2,200 credits.
- Outcomes (GEMMA_LOG.md). **The self-splice on v3u meets the wrapper rule: 207 of the pooled 257 against 196, 62
  against 52 on dev unseen objects, 52 against 51 on the second dev set; a live run of the eval command confirms
  207.** By the rule it becomes the official entry; the manifest has not been changed and waits for the
  participant. Caveats: the second-dev lead is one task; 11 of the 16 helped tasks are cellar and toothbrush; on
  v7 seed 1 the same wrapper adds 1 task. Voter sets: none replaces the three-way vote (best 214). Wording check:
  196, 199 and 196 of 257. Regression check: MMLU 175 against 171, GSM8K 88 against 87, open requests graded
  worse 19, same 31, better 10. Frontier line: `gpt-6.2-astra` at xhigh passes 154 plain and 192 with examples.
- Broad name set v10, build only, no training (GEMMA_LOG.md). Names are keyed by head noun, plus phrase-keyed
  names where the head noun is already a training name (Claude's choice, to get past about 700 names; each such
  label is flagged against the head noun's range). Held-out removal: unseen-object names of dev, dev2 and test,
  the split's held-out lists, eval object names with no training row, and anything sharing a head word or WordNet
  synset. 40 names were held out with seed 20261203; a first draw was discarded before any label because the keep
  filter lacked the sense question. The v10 labels filter training rows only and are no scoring reference.
- The fresh set (`scenespec/data/fresh_v0.jsonl`, 120 tasks over the 40 held-out names) is scored once, at the
  end, for the final candidates only, and not before the participant approves its ranges
  (`scenespec/data/fresh_v0_review.csv`). Its files are never staged into a job.

## 2026-12-03, night. Self-splice is the official entry; fresh set frozen; v10 rule

- Participant, after the report at `dab66ded`:
  1. **Official entry: the self-splice on v3u, by the rule.** `eval_command` and `run.command` use it. Plain v3u
     and the three-way vote go in `result.points`. `final_review` stays false. Both caveats go in the notes and
     the writeup: 11 of the 16 helped tasks are cellar and toothbrush, and the second-dev lead is one task.
  2. The three-way vote stays the extra system result at 214. Voter set b (one adapter plus the few-shot prompt,
     212) goes in the writeup as a point.
  3. The frontier line goes in the writeup with cost per scene for the frontier model and for ours.
  4. Broad labels: the participant checked the 60 by hand. 53 fine; 4 under the size bound (emerald, sapphire,
     zircon, optocoupler); 3 doubtful (ethernet adapter, line clip, caviar spoon). The labels held up and the web
     medians did not; noted in the writeup.
  5. Fresh set: the participant reviewed all 40 names. 23 stay with the participant's ranges, 17 go
     (`scenespec/sizes/freeze_fresh_v0.py` holds ranges, notes and reasons as given). The scorer is not changed.
     Every kept sentence the parser could not read is rewritten into a form it reads, same object, target and
     relation (16 sentences, by Claude, each checked with the parser). **The set is scored once, at the end, and
     is reported as a rare objects check, not a headline. The 17 dropped names stay out of training too.**
     Claude's choices: the gripper rule is "supported" for all 23 (every low middle extent is 8 cm or less);
     targets are copied unchanged from the dev references.
  6. Gallery: the four clips are re-rendered from the official method's scenes.
- **Rule for v10, logged before any v10 score exists: v10 replaces v3u as the adapter only if, with the
  self-splice on, the mean of its two seeds beats 207 by 8 or more on the pooled 257 (215 or more) and is not
  below 52 on the second dev set.** Rows: the v3u rows plus the broad rows, minus phrase-keyed rows whose label
  is outside the head noun's reviewed range, minus every name whose label has an extent under 0.5 cm. Two seeds,
  v3u settings. The self-splice for a v10 adapter uses the v10 training names as its training list (Claude's
  reading: "names not in the training list" means the list of the adapter being wrapped).
- Regression check, clean rerun: MMLU 1,000 and GSM8K 300 with a fixed seed and exact match; the same 60 open
  requests with a 1,200 token limit, each pair graded twice with the order swapped, only agreeing verdicts
  counted; for the 10 refusal requests, declined / complied / complied with a warning per model.
- Caps: Hugging Face 14 dollars, OpenAI 20 dollars. Test set unscored.
- Outcome (GEMMA_LOG.md). v10: 196 and 185 plain, 211 and 198 with the self-splice (mean 204.5, needed 215);
  second dev 54 and 52. **The rule is not met; v3u stays the adapter.** Regression rerun: MMLU 820 against 808 of
  1,000, GSM8K 293 against 290 of 300, open requests with both orders agreeing 9 better, 32 same, 13 worse, 6
  disagree; refusals declined 8 against 7. New wording: self-splice 209 and 206 against 207. Fresh clone of the
  rebuilt clean branch: 207. The test run plan is in NOTES.md and waits for the participant's go.

## 2026-12-04. Organizers' news; decisions after the report at 06e5a802; rules for the next block

Everything in this entry is logged before any score it governs exists.

- **News from the organizers** (source: the participant, from Discord and the Discord FAQ updated December 3; not
  read by Claude). (1) The deadline moved to December 13. (2) A submission may train and use several models, as
  long as the trained model is the track's model. (3) A fine-tune that gets worse at general tasks loses points;
  their check covers instruction following, general knowledge, math and tool use, with private sets. (4) One
  submission per team per track is judged; the same method on a different model may go to a second post-training
  track as its own branch, manifest and writeup. (5) The eval may take up to 2 hours; they prefer an eval that
  calls a vLLM server but run the command as written. (6) They retrain the top five entries from the training
  command. (7) The writeup must be on a Hugging Face Space or Lovable; text generated in one go costs points, so
  the participant writes the prose. **Claude writes no writeup prose from here on: figures, tables and data
  only.** (8) Trajectories are needed to be eligible for the best overall prizes.
- **Decisions.** (1) Test run: not now. The plan is Thursday December 10, on the participant's go. **Nothing is
  scored on the test set, the fresh set or set B before that.** (2) v10 is closed and v3u stays the adapter.
  Result as recorded: seven times more names did not improve sizes on unseen names. (3) The regression numbers
  stay in `limitations` for now. (4) Gallery and large result files go into the private dataset repo so the clean
  branch can fetch them. (5) The broad data is kept for release as an extra dataset. (6) The three-way vote is a
  candidate for the official entry again, because several models are allowed; no change now. The official method
  will be chosen on set A (below), by a rule the participant sends before any set A score. (7) RL is the
  teammate's work; Claude starts no GRPO run.
- **Rule for the donor vote.** It replaces the self-splice as the official entry only if it beats it on dev
  unseen objects (62), is not below it on dev2 (52), and is ahead on the pooled 257 by 8 or more (215). Fixed
  choices: the object size is the per-rank median of every finished donor among the few-shot prompt, v3u at
  strength 0.5, the direct question and the thinking question; with an even count, the geometric mean of the
  middle two. Then the same splice, check and chain as the self-splice, for names not in the training list only.
  One try. Every subset of the four donors, and the version with v3u at full strength as a fifth voter, are
  scored for information only. The direct-question prompt is written once (`scenespec/prompt.py`,
  `build_size_question`), before any score, with no example from a held-out name, and is not tuned. The thinking
  donor is the same question with thinking on and a 4,096 token limit. Claude's readings, fixed here: a donor is
  "finished" on a task when its answer yields three positive sizes (for the two scene donors, when the answer
  parses as a scene); "per-rank" means each donor's three sizes are sorted first, as in the self-splice; the
  chain's second step stays the v3u strength 0.5 answer as written.
- **Rule for v11 (replay of general rows).** v11 replaces v3u only if both hold: on each of the four general
  checks (MMLU 1,000, GSM8K 300, 200 IFEval prompts, 200 function-calling prompts) it is within 1 point of base
  or better; and with the self-splice on, the mean of its two seeds on the pooled 257 is 203 or more and its mean
  on dev2 is 50 or more. If it passes, seed 0 is the adapter. Claude's reading: "1 point" is one percentage
  point of that check's score, and each seed must meet the first condition.
- **Bigger held-out set.** Built now; nothing on it is scored until the participant has approved the references.
  It is split by name with a fixed seed into set A and set B of equal size. **Set A is for decisions from now on.
  Set B is sealed and is scored once, at the end, with the test set.** Its references come from the frontier
  model, so that model's own score on this set is flattered. The split seed is 20261204.
- **Rule for a new adapter from the RL work.** It replaces v3u only if, with the official wrapper on, the mean of
  two seeds beats the official entry by 8 or more on the pooled 257 and is not below it on dev2.
- Modal: the spend limit stays 0 and no job may go past the credit; the balance is checked before any Modal job.
- Caps for this block: Hugging Face 17 dollars, Modal 20 dollars once the credit shows, OpenAI 120 dollars,
  Firecrawl 2,000 credits.
- Held-out set v1, Claude's choices (2026-12-04, before any reference exists): "every candidate" is every entry
  that passed the pool's own object filter in the v5 pool (trimmed file) or the v6 pool; names with a row in
  sft_v6b (the vote's second adapter) are removed as well as v3u names; the head-word and synset rule runs
  against v3u, sft_v6b, dev, dev2, test and all 40 fresh names; parser-unreadable names are removed before the
  draw. The frontier model gets the name with its definition. Agreement: a group of four or five estimates with
  a common value on every extent, all five if they agree, else the group of four with the narrowest proposed
  range. Targets come from the train_v1 target list (16 containers, 19 surfaces). Sentences are real training
  sentences with the name swapped in. A task that cannot fit by the proposed range is flagged, not dropped. With
  an odd count of kept names the last shuffled name goes to neither set.
- Donor vote, one more fixed choice (before any score): the few-shot donor is the base model with the
  `fewshot_v0` examples, the same answers the three-way vote uses.
- 2026-12-04, outcomes so far (GEMMA_LOG.md). **Donor vote on saved answers: 215 of the pooled 257, 70 on dev
  unseen objects, 52 on dev2. The rule is met, at the bar on the pooled count and on dev2.** By the rule it would
  replace the self-splice; the manifest is not touched and the official method is chosen on set A by the
  participant's rule. General checks: v3u against base is -1.2 points on MMLU, -1.0 on GSM8K, +2.0 on IFEval and
  -6.5 on tool use. v11 is built with 962 replay rows, not about 1,200: 238 base answers were cut at the 512-token
  limit and dropped (Claude's choice of limit, made before any v11 score).
- Claude's choices for the general check, made before any score: the tool-use set is
  `glaiveai/glaive-function-calling-v2` (the xlam set is gated for this account); check and replay rows come from
  the same public set with no prompt in common; the format-following replay prompts are Alpaca instructions with a
  format constraint from a list of twelve written by Claude.
- 2026-12-04, later outcomes (GEMMA_LOG.md). **Donor vote, live run of the eval command with `--donor_vote`
  (off by default): 215 of 257, the same as on saved answers; with no adapter the command scores 75.** v11, two
  seeds: with the self-splice 204 and 207 on the pooled 257 (mean 205.5, needed 203) and 52 and 53 on dev2 (needed
  50), so the second condition of its rule is met. First condition, measured so far on seed 0 only: IFEval 167
  against 169 for base (-1.0 point), tool use 168 against 166 (+1.0). MMLU and GSM8K on seed 0 and all four checks
  on seed 1 are not run, because the Hugging Face cap of 17 dollars is used up (about 16.45). **The v11 rule is
  undecided; v3u stays the adapter.**

## 2026-12-04, afternoon. Participant's reply to the report at e325d191: decisions and rules for the next block

Everything here is logged before any score or answer it governs exists, except where a line says otherwise.

- **Donor vote:** the result stands as recorded (215 of 257, 70 on dev unseen objects, 52 on dev2, rule met at the
  bar). The manifest stays on the self-splice until set A decides.
- **The three-way vote is closed as a candidate for the official entry.** Reason: the donor vote reaches the same
  count with one trained adapter, and the organizers retrain from the training command. Its row stays in the
  tables as an extra.
- Because of that, names that only `sft_v6b` or v10 trained on are allowed in the held-out set. The training list
  that matters is the v3u list, which v11 shares.
- **Rule for the official method on set A (no set A answer exists).** Adapter: whichever stands after the v11
  rule. One GPU job on set A saves every answer: the adapter at strength 1.0 and at 0.5, few-shot, the direct
  question, the thinking question. Both methods are computed from those saved answers. Score: tasks passing
  stages 1 to 3, as on dev. The donor vote becomes official only if it beats the self-splice on set A by 2 percent
  of the set A tasks or more, rounded up (6 with 300 tasks). Otherwise the self-splice is official, because it
  costs about a third as much per scene. One try. No change to prompts, donors or thresholds after set A is seen.
  Set A is scored only after the participant approves the references, and not in this block. Set B and the fresh
  set are scored once at the end with the test set, using the chosen method plus the plain adapter, base Gemma and
  the few-shot row.
- **Set A and set B names and references never enter any training set and are not passed to the RL work.**
- In this block nothing is scored on the test set, the fresh set, set A or set B, and no model answer is generated
  for a set A or set B task.
- **Second rule for v11, added today, written after v11 seed 0 was seen on IFEval (167 against 169 for base) and
  tool use (168 against 166), and before any other general-check number of v11 exists.** If v11 misses the rule
  logged this morning, it still replaces v3u when both seeds have tool use within 1 point of base or better and no
  other check more than 2 points below base. The miss then goes into `limitations` with the numbers. If either
  rule passes, v11 seed 0 is the adapter. If neither passes, v3u stays and the tool-use gap stays in limitations.
  The donor vote with v11 in place of v3u, from saved answers, is report only and decides nothing.
- **Held-out set v2.** The v1 files stay. v2 holds only objects a robot arm could pick and place on a table. Every
  name is put to the OpenAI model (`gpt-6.2-astra`, xhigh) and to the strongest xAI model listed for the key
  (`grok-4.7`), separately, with the name and its definition; yes only when both say yes. The question, written
  once before any answer:

      Object name: {name}
      Definition: {definition}

      Decide whether this is an everyday tabletop object that a robot arm could pick and place. Answer yes only
      if ALL of these hold:
      1. A typical adult knows the word without looking it up.
      2. It is a physical object a person can pick up with one hand.
      3. It would plausibly sit on a table, counter, desk or workbench.
      4. Its usual longest side is between 1 cm and 30 cm.
      5. A Franka robot arm with a gripper that opens 8 cm could pick it up and place it: the object usually has a
         side of 8 cm or less that the gripper can close on.
      6. It is one solid item: not a liquid, a powder, a pile, or a thing fixed in place.
      7. It is not a weapon, a drug or a living animal.

      Reply with one JSON object and nothing else:
      {"known_word": true|false, "one_hand": true|false, "tabletop": true|false, "size_1_to_30_cm": true|false,
       "gripper_can_hold": true|false, "one_solid_item": true|false, "not_weapon_drug_animal": true|false,
       "everyday_tabletop": "yes"|"no", "reason": "<one short sentence>"}
      "everyday_tabletop" is "yes" only when all seven are true.

  v1 names that pass keep their set and their references. A v1 name that fails only because the word is rare goes
  to `heldout_rare_v1` (unscored). Names that fail the gripper or solid-item condition are dropped and listed with
  the reason. Refill to 100 names per set: first v5-pool or v6-pool names not in the v3u list, most common first,
  then category names from public object lists (LVIS, Objects365). Every candidate passes the head-word and synset
  rule against v3u, dev, dev2, test, all 40 fresh names and the names already in v2, counts as unseen under the
  eval command's own test, and passes the question above. References for new names as in v1 with the OpenAI
  model; the xAI model answers the same size question five times and its range is built the same way. A name is
  dropped when the two ranges do not overlap on at least one extent, and flagged when the xAI middle value is
  outside the OpenAI range on any extent; the same check runs on the v1 names that passed. The final range is the
  OpenAI range. Only names where the gripper rule is supported go into a set. New names are assigned at random
  with seed 20261204, keeping the sets equal. Three tasks per name (v1 names keep sentences 1 to 3). If fewer than
  100 per set pass, the count stands; the filter is not loosened. Known limit: the references come from two labs,
  so those labs' own rows on this set are flattered.
- Claude's readings for v2, fixed before any answer: a v1 name is "rare only" when, in both models' answers,
  every condition marked false is condition 1; a name with any other condition false in either model's answer is
  dropped and listed with those conditions (not only the gripper and solid-item ones); "the xAI middle value" is
  the midpoint of the xAI range on that extent; "most common first" uses the pool's own frequency rank.
- **Real shapes in pictures and clips** are cosmetic: the spec format, the checker and every score stay as they
  are. The comparison page is not changed until the participant approves the contact sheet.
- Caps for this block: Hugging Face raised from 17 to 20.50 dollars (only the v11 checks), Modal 0 (the dashboard
  shows 2.23 dollars; the credit has not landed), OpenAI 30 dollars, xAI 40 dollars, Firecrawl none.
- 2026-12-04, afternoon, outcome (GEMMA_LOG.md). v11 on the four checks, points against base: seed 0 MMLU -0.7,
  GSM8K 0.0, IFEval -1.0, tool use +1.0; seed 1 MMLU -0.1, GSM8K -1.3, IFEval 0.0, tool use 0.0. **The rule logged
  this morning is missed (seed 1, GSM8K). The second rule passes. v11 seed 0 is the adapter;** the manifest is not
  touched yet. On the pooled 257 it scores 194 alone, 204 with the self-splice and 213 with the donor vote, against
  196, 207 and 215 for v3u. The miss goes into limitations with the numbers.

## 2026-12-04, evening. Decisions, the hand review of held-out v2, set A rule restated, Modal

Written before any set A answer exists and before any Modal job of this block.

- **v11 seed 0 is the adapter, by the second rule.** Recorded cost on the 257 dev tasks: 204 with the self-splice
  and 213 with the donor vote (v3u: 207 and 215).
- **The xAI rows stand as recorded.** `grok-4.7` with few-shot v1 at 210 of 257 is the frontier row to beat.
- **The contact sheet v0 is not approved** for the comparison page. A sheet v1 is made (textures, a third mesh
  source, closer camera); the comparison page stays as it is until a sheet is approved.
- **Held-out v2: the participant reviewed all 200 names of `heldout_v2_review.csv` by hand.** The references are
  approved once the following is applied exactly (`scenespec/tasks/apply_heldout_v2_review.py`):
  1. 60 names are dropped, in five reason groups (adult or hygiene item, 6; the word in the sentence points to a
     different thing or to nothing clear, 27; vague word with no typical size, 18; too small, too thin or usually
     a pile, 8; explosive, 1). The lists are in the script.
  2. **Range rule, the participant's hand review decision; it replaces the earlier line that the xAI range cannot
     change a range.** For each extent the final range runs from the lower of the two low ends to the higher of
     the two high ends of the OpenAI and xAI ranges.
  3. 32 names then get the participant's own ranges (in the script, smallest, middle, largest in cm).
  4. The scorer's supported test runs again on the final ranges; a name no longer supported is dropped and listed.
  5. After the drops set A has 72 names and set B 68. Two names move from set A to set B, picked at random with
     seed 20261204, so each set has 70 names and 210 tasks. If step 4 drops a name the sets are balanced again
     the same way.
  6. Sentences stay as they are. The commit that holds the rebuilt task files is the freeze of set A and set B.
- Claude's readings, fixed before the script ran: a name with no agreeing xAI range keeps its OpenAI range unless
  it has an override; "picked at random with seed 20261204" is `random.Random(20261204).sample(sorted(names of
  the larger set), k)`; "supported" is the same function the v2 builder used (`build_heldout_v2.supported`), and
  every task is also put through `geometry.unsupported_reason`; if balancing needs an odd move, the extra name of
  the larger set (picked the same way) goes to neither set.
- **Known limits of held-out v2:** the set leans toward small food items, and the references come from two labs
  plus the participant's hand review, so those labs' rows on it are flattered.
- **Set A rule, restated.** The donor vote becomes official only if it beats the self-splice on set A by 2 percent
  of the tasks or more, rounded up: with 210 tasks, by 5 or more. Otherwise the self-splice is official. One try.
  No change to prompts, donors or thresholds after set A is seen. The adapter is v11 seed 0; "names not in the
  training list" uses the v11 training names. v11 seed 1 on set A is report only. If an error is found in how the
  review was applied, it is fixed, logged and rescored from saved answers; the GPU job is not rerun and no
  reference changes for another reason. Set B, the fresh set and the test set stay unscored and no model answers
  a set B task.
- **Frontier rows on set A** (astra plain and few-shot v1, grok plain and few-shot v1, the dev prompts) are marked
  as flattered by the references.
- **Modal.** GPU jobs run on Modal from now on. The participant read the balance at 202.23 dollars; the spend
  limit is 0 and stays 0; no job may go past the credit; the balance is checked before each job. Before set A, a
  parity check: the eval command with the self-splice on the 257 dev tasks with v11 seed 0, expected 204. If the
  count differs, work stops and the changed tasks are reported before any set A job. Hugging Face: 0 new spend
  (the 31.71 dollars are the reserve for December 10); if Modal fails, Hugging Face under a cap of 6 dollars, and
  the participant is told.
- Caps for this block: Modal 25 dollars, OpenAI 15 dollars, xAI 10 dollars.
- 2026-12-04, evening, outcome. Held-out v2 after the hand review is frozen at commit `e175b82a`: set A 70 names
  and 210 tasks, set B the same; the supported test dropped no name; `shortcake` and `awl` moved from A to B.
  The training-name list used for v11 is `train_names_v3u.json` (v11 adds no object name).
- 2026-12-04, evening, outcome. **The parity check gave 203 against the expected 204, so no set A job was started
  and no set A answer exists** (not from Gemma, not from the frontier models). The changed task and the measured
  cause are in NOTES.md. The participant decides how to go on.

## 2026-12-04, night. Parity decision, headline rule, set A goes ahead

Written before any set A answer exists and before the donor vote's eval-command run on dev.

- **203 is the eval command's own number for v11 seed 0 with the self-splice on the 257 dev tasks. It is accepted.
  The eval command is not changed.**
- **Headline rule, from now on:** every headline number in the manifest, the tables and the page comes from the
  eval command itself. Numbers computed from saved answers made with other batches are labeled as such and are
  never a headline.
- **Known limit:** answers depend slightly on which tasks share a batch. Between the eval command's batches and
  the saved-answer batches 15 of 157 strength 0.5 answers changed and 1 task changed between pass and fail.
  Between Modal and Hugging Face 1 of 257 full-strength answers differs, with no change in pass or fail.
- The eval command with `--donor_vote` runs on the 257 dev tasks with v11 seed 0 on Modal. Its count is the eval
  command's own dev number for the donor vote and replaces 213 in the tables.
- **Set A rule, restated, unchanged:** the donor vote becomes official only if it beats the self-splice on set A
  by 5 tasks or more out of 210. Otherwise the self-splice is official. One try. No change to prompts, donors or
  thresholds after set A is seen. One GPU job with v11 seed 0 through `scenespec/save_answers.py` (the eval
  command's own generation path; no reference on the GPU machine); scoring on the Mac with
  `sizes_heldout_v2.json`. v11 seed 1 on set A is report only. Frontier rows on set A (astra and grok, plain and
  few-shot v1) are marked as flattered by the references. An error in how the references were applied is fixed,
  logged and rescored from saved answers; the GPU job is not rerun and no reference changes for another reason.
- Claude's readings, fixed before any set A answer: "Gemma few-shot" on set A is the base model's few-shot v0
  answer saved by the donor-vote path (the same prompt as the dev row); the seed 1 extra uses seed 1's own
  answers at 1.0 and 0.5 and, for its donor vote, the base-model donors saved by the seed 0 job (they do not
  depend on the adapter); the two methods "disagree" on a task when their final answers differ, and the count of
  tasks where pass or fail differs is given next to it.
- **Second model trial (Ministral 3 8B)** starts only after the entry has moved and is pushed. Trial only: no
  branch, no manifest, no change to any Gemma file. Time box: two failed GPU attempts or 12 dollars.
- **Contact sheet v1 is approved with two fixes** (a named colour that the mesh does not show: texture dropped,
  mesh tinted; a better mesh for cellar or the box). Then the meshes go on the comparison page and the gallery
  clips are rendered again in looks-only mode, with a line that the physics and the score use the box.
- Caps for this block: Modal 35 dollars, OpenAI 15 dollars, xAI 10 dollars. Hugging Face 0.
- 2026-12-04, night, outcome. The eval command with `--donor_vote` on the 257 dev tasks, v11 seed 0, on Modal:
  alone 194, self-splice 203, **donor vote 213**. This is the eval command's own dev number for the donor vote.
- 2026-12-04, night, outcome. **Set A, scored once (`scenespec/results/set_a_v0.json`): self-splice 147 of 210,
  donor vote 157 of 210. The donor vote leads by 10, the rule asks for 5 or more: the donor vote is the official
  method.** v11 seed 0 alone scores 147, so the self-splice adds nothing on set A. The two methods' final answers
  differ on 198 tasks; pass or fail differs on 26 (18 pass only with the donor vote, 8 only with the
  self-splice). Report only: v11 seed 1 scores 126 alone, 143 with the self-splice, 151 with the donor vote.
  No error was found in how the references were applied.
- 2026-12-04, night, outcome. The entry moved to v11 seed 0 with the donor vote (manifest, recipe, training
  command, checkpoint repo root, large files, clean branch; `final_review` false). Clean-branch rerun from a fresh
  clone on Modal: 194 alone, 203 with the self-splice, 213 with the donor vote, 2,103 s; the same counts as the
  eval command from the work tree.
- 2026-12-04, night, outcome. The second-model trial stopped at its time box after two failed GPU attempts
  (launcher configuration, under 0.25 dollars); no model was trained and no number exists. The participant
  decides whether a third attempt runs.

## 2026-12-05. Set A becomes a development set; analysis variants; the rule for a five donor vote

Written before any number of this block exists.

- **The donor vote with v11 seed 0 is the official entry, by the set A rule. The manifest stays as it is.**
- **Set A is a development set from now on.** Set B and the test set stay sealed and are scored once at the end.
  The fresh set is scored once at the end as before.
- **The official entry changes again only through the five donor rule below.**
- **Analysis from saved answers (no GPU, no paid call), on dev and on set A.** Fixed before it is computed: one
  more variant next to the vote over every subset of the four donors. The thinking donor is used only when the
  three fast donors (few-shot, the adapter at 0.5, the direct question) disagree, meaning that on some rank the
  largest of their sizes is more than 1.5 times the smallest. Claude's reading: the test is over the fast donors
  that finished; with fewer than two finished fast donors the thinking donor is used. Everything else is as in
  the donor vote (median per rank, splice, check, chain). Information only; no variant here changes the entry.
- **Size table and neighbors donor.** A table of object names with sizes is built from our name pools and the
  WordNet, LVIS, THINGS, Open Images and Objects365 lists. A name stays when a frontier model says it is one
  solid physical object a person can pick up with one hand. Removed: every object name of dev, dev2, the test
  set, the 40 fresh names, set A and set B, and every name that shares a head word or a WordNet synset with one
  of them (the `shares` rule of `build_name_pool_v10.py`, as before). astra and grok are asked separately for a
  low and a high on each of the three sorted extents; a name stays when the two ranges overlap on all three.
  The typical size per extent is the geometric mean of the lowest low and the highest high. The v3u training
  names go in with their training sizes. Every table name is embedded with a small public embedding model on
  CPU; a task name that is not in the training list gets its 8 nearest table names. The neighbors donor is base
  Gemma, thinking off: the prompt lists the 8 neighbors with their typical sizes and then asks the direct size
  question. The prompt is written once, before any score, and is not tuned. A reference row with no model: the
  per rank median of the 8 neighbors' sizes.
- **Five donor rule. One try.** The five donor vote is the median of every finished donor among the current four
  and the neighbors donor, followed by the same splice, check and chain. **It replaces the donor vote only if it
  scores 165 or more of 210 on set A (8 or more above 157) and 213 or more on the pooled 257 dev tasks.** Every
  subset is scored for information only. If the rule passes, the vote goes behind a flag that is off by default,
  the eval command runs once on dev, and the manifest is not touched. The table, the embeddings and the embedding
  model must work in the judges' rerun: public files only, no tokens, nothing installed.
- **Second model trial, third attempt approved:** the one variable fix, then the same plan. Stop after one more
  failed GPU attempt or 8 dollars.
- Caps for this block: Modal 20 dollars, OpenAI 60 dollars, xAI 60 dollars. Hugging Face 0. Firecrawl none.
- 2026-12-05, fixed before any neighbors answer or score exists (Claude's readings and choices):
  - **Exclusions.** Removed from the table: the object names of dev, dev2, the test set, set A, set B and the 40
    fresh names that are not v3u training names, and every candidate that shares a head word or a WordNet synset
    with one of them. The v3u training names (some are dev and test names of seen objects) go in with their
    training sizes, as the rule says: per rank, the median over the name's v3u training rows.
  - **Filter model:** grok-4.7 answers the one-hand question in batches of 50. Sizes: astra and grok, batches of
    25, one question text for both (`scenespec/tasks/build_size_table.py`). The effort for astra is chosen from
    a pilot so that the whole list fits the caps; it is recorded with the table.
  - **Embedding model:** `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243` (Apache 2.0, public, 90
    MB), run through transformers on CPU with mean pooling; nothing is installed. Table names are embedded at
    run time, so no embedding file is stored.
  - **What is embedded for a task:** the object phrase of the task's contract, as written (for example "salt
    cellar"), not the head noun alone.
  - **Prompt** (`scenespec/neighbors.py`, `NEIGHBORS_QUESTION`): one line of introduction, the 8 neighbors
    nearest first as "name: L x W x H cm" with the typical size largest first, then the direct size question
    unchanged. Thinking off, 64 new tokens, batch 32, as the direct donor.
  - **Reference row:** per rank, the median of the 8 neighbors' typical sizes; scored as that size spliced into
    the adapter's full-strength scene with the same check and chain, and its size in range is reported alone.
  - **Saved answers used for the rule:** dev is the eval command's own run (`m_dev_dv.json`, 213); set A is the
    job that gave 157 (`m_a_s0.json`). The neighbors donor is one new Modal job over the dev unseen-name tasks
    and set A; the five donor vote is scored from saved answers on the Mac.
- 2026-12-05, outcome. **Five donor rule: not met. The donor vote with v11 seed 0 stays the official entry.**
  Scored once from saved answers (`scenespec/results/five_donor_v0.json`): the five donor vote passes 166 of 210
  on set A (165 needed, donor vote 157) and 211 of 257 on dev (213 needed, donor vote 213). No flag was added,
  the eval command was not run again and the manifest was not touched. Subset scores are in NOTES.md, for
  information only.
- 2026-12-05, outcome. Size table v1 (`scenespec/data/size_table_v1.json`): 15,989 candidate names after 3,309
  were removed by the exclusions; 8,595 passed the one-hand question (grok-4.7, low reasoning effort; the first
  14 batches at its default effort); astra (xhigh) and grok (low) agreed on 7,629; with the 146 v3u training
  names the table has 7,775 names. 60 names for the hand check: `scenespec/data/size_table_v1_handcheck60.csv`.
- 2026-12-05, outcome. Second-model trial, third attempt: the smoke job passed with `HALO_SCRATCH` set.
- 2026-12-05, outcome. Second-model trial (Ministral 3 8B, trial only): base plain 0 and base few-shot 0 of 257
  (every base answer is wrapped in a code fence that the strict JSON stage rejects; with the fence removed, 24
  and 55, information only), tuned alone 159, tuned with the self-splice 171. Training 36.6 minutes on one H100;
  about 3.70 dollars for both jobs. No branch, no manifest, no Gemma file changed.
- 2026-12-05, money for the block. Modal 4.38 (cap 20), balance about 185.91. OpenAI 31.88 by the ledger (cap
  60). xAI 17.04 by the ledger (cap 60), plus at most about 0.80 for 16 calls that were in flight when the first,
  slow filter run was stopped and so were billed but not written to the ledger. Hugging Face 0. Firecrawl 0.

## 2026-12-06

Block of December 6 (final version). Logged before any score of this block exists.

- **News from the organizers** (the participant read the Discord FAQ updated December 5 and the guide pages How
  to submit and Post-training):
  1. Eval time limit: 2 hours for one run of the eval on our model with one seed. The base run and start-up do
     not count.
  2. They rerun the eval on base and on ours with 3 seeds. Then they make fresh items of the same kind that
     nobody has seen, from our eval's generator if it has one, and rerun both models on them. The gain has to
     hold there.
  3. Contamination check: exact and near-duplicate overlap between the training data and both the eval and the
     fresh items.
  4. A general check, a read of 100 random training rows, and for the top 5 a retrain from our recipe and seed
     followed by the eval and the fresh items again.
  5. `run.command` is the fine-tuning run. `finetune.eval_command` is the eval. Both run from the submission
     branch.
  6. They run the eval command as written and change the model and the seed through our own arguments, which we
     must document.
  7. Scoring: result on our eval and on the fresh items 35, usefulness 20, data and evals 20, writeup 25.
  8. The model card and dataset card must say the model and data are for the White Circle Halo competition and
     that the model was trained with Halo.
  9. Partner prizes are judged from what ran on the platform and how much: hours, tokens, spend, with links to
     the code that calls it.
  10. Checklist: no secrets in the repo or its history, no file over 10 MB, and the public fork must match the
      latest code in the private repo.
- **The neighbors donor is closed.** The five donor rule failed on dev.
- **The official entry stays the four donor vote with v11 seed 0, exactly as at 9163b08b.** The time limit is per
  run and we take 39 minutes. The three fast donors (few-shot, adapter at 0.5, direct question; no thinking
  question) go behind their own flag, off by default, as a cheaper setting: 214 on dev, 156 on set A, about 16
  minutes (saved-answer numbers of December 5).
- **The Gemma method is locked:** no change to the adapter, the donors, the prompts or the thresholds.
- **Set A is a development set. Set B and the test set stay sealed and are scored once at the end.**
- **Manifest:** `run.command` becomes the training command and `minutes` the training time; the eval stays in
  `finetune.eval_command`. The note that the command cannot run at `base_commit` is removed. The training
  command must be safe on a clean machine. The eval interface is documented: `--adapter` takes a Hub ID or a
  local folder, no `--adapter` scores the base model, `--seed` sets the seed, the last printed line is the
  judged score.
- **Retrain rehearsal:** from a fresh clone of the clean branch on Modal, the training command with seed 0, then
  the eval command on dev with the new local adapter; the three scores are reported next to 194, 203 and 213.
- **Fresh item generator** (`scenespec/make_items.py`): no network, no model, CPU. Object names from
  `size_table_v1`, by default only names that came from the common object lists (LVIS, THINGS, Open Images,
  Objects365, DROID) and not from WordNet alone. Two buckets, half each: unseen (not in the training list by the
  eval command's own test) and seen (training names). Every item passes the scorer's supported test with the
  table range; targets come from the reviewed target list; sentences come from a small grammar and none may
  equal a training sentence, even with the object name swapped; only sentences the task parser reads are kept.
  Size lookup in the eval: the reviewed files first, `size_table_v1` second; a name or target with no range is
  named in a printed line and the task counts as unsupported. **The test, scored once: 1,000 items, seed
  20261206, base Gemma and ours through the eval command on Modal, reported by bucket for base, the adapter
  alone, the self-splice and the donor vote.** Known limit: the table ranges are agreed by two model labs and are
  not hand reviewed; the participant hand checks the 60 name sample.
- **Contamination report** (no GPU): for dev, dev2, the test set by bucket, the 69 fresh tasks, set A, set B and
  the 1,000 generated items: exact sentence matches with the training prompts, near duplicates, sentences equal
  to a training sentence with only the object name changed, and object names shared with training. Reading the
  sentences of sealed sets for these counts is allowed. No model answers and no scoring.
- **Parts 7 to 9 start only after parts 1 to 6 are done and pushed.** Scenes at scale (about 6,000 scenes, v11
  seed 0, the three fast donors for names not in the training list, stop at 40 dollars on Modal); a bigger
  leaderboard (astra and grok on the 1,000 items, one smaller model from each lab, up to 5 open models through
  Nebius Token Factory; our own Gemma rows never come from there); Ministral 3 8B as a possible second entry (an
  option that removes one code fence before the JSON stage, used for every Ministral row and for no Gemma row;
  two seeds; stop at 25 dollars on Modal; no branch and no manifest yet).
- Caps for this block: Modal 90 dollars, OpenAI 90 dollars, xAI 60 dollars, Nebius 25 dollars of credit. Hugging
  Face 0. OpenRouter is not used.
- The session log now holds a seventh secret, the Nebius key pasted on 2026-12-06; it is in `.env` only.
- 2026-12-06, fixed before any generated item was scored (Claude's readings and choices for the generator):
  - **Object name of a generated item** is the table phrase itself. The unseen bucket leaves out a phrase whose
    head noun is a training name (64 common-list names), so "not in the training list" holds for the phrase and
    for its head.
  - **Common object lists:** each table name now carries `lists` (LVIS, THINGS, Open Images, Objects365, DROID
    task labels), added by `build_size_table.py table`; nothing else in the table changed. 884 of 7,775 names
    are in a list (738 not training names, 146 training names).
  - **Range of a table name in the scorer:** per sorted extent, the lower low end and the higher high end of the
    two labs' ranges, as for sets A and B before the hand review. A training name uses its reviewed range
    (`sizes_v3_names_reviewed.json` holds all 146).
  - **Targets:** 13 containers and 7 surfaces of the reviewed target file, fixed in `make_items.py`; an item is
    made only when some object inside its range fits the target (`can_hold`, the rule of the held-out sets).
  - **Grammar:** 9 placing verbs, 5 picking verbs, 4 relation words for "in" and 3 for "on", an optional colour
    on the object (share 0.25) and an optional colour, material or size word on the target (share 0.5). A
    sentence is rejected when it equals a training sentence with the object phrase masked
    (`scenespec/data/train_templates_v11.json`, 885 masked training sentences).
  - **Lookup in the eval:** `--sizes` first, then `sizes_v3_reviewed.json`, `sizes_v3_names_reviewed.json`, then
    the size table. Checked on dev, dev2, test, fresh, set A and set B with their own files: no task changes
    between supported and unsupported (supported test only, no scoring).
  - **Fast donors:** `--fast_donors`, off by default, not usable together with `--donor_vote`.
  - **Training command:** runs Halo's SFT script directly when whitehalo is not installed, with the same keys.
- 2026-12-06, outcome. **Retrain rehearsal** (job `m_re`, fresh clone of the clean branch at 621b63f7, stock Halo
  image, no whitehalo): the training command with seed 0 took 1,453 s; the eval on dev with the new local adapter
  gives alone 195, self-splice 203, donor vote 212 of 257, next to 194, 203 and 213 for the submitted adapter.
  The answers are not identical: 85 of 257 full-strength answers and 35 of 157 strength 0.5 answers are the same
  text; the three base-model donors are identical (157 of 157 each). 17 tasks change between pass and fail for
  the adapter alone.
- 2026-12-06, outcome. **The 1,000 generated items, scored once** (seed 20261206, 500 unseen and 500 seen, 229
  and 146 distinct names; `scenespec/results/generated_1000_v0.json`): base Gemma 168 (seen 120, unseen 48);
  adapter alone 634 (439, 195); self-splice 647 (439, 208); donor vote 653 (439, 214). The run with the donor
  vote took 8,235 s (137 minutes), 5,834 s of it the thinking answers for 500 unseen tasks: **over the 2-hour
  limit at this item count and unseen share.** From the same saved answers, `--fast_donors` gives 654 (439, 215)
  in an estimated 2,401 s (information; the entry is not changed).
- 2026-12-06, outcome. Scan of the clean branch: no key or token, no file over 10 MB, 4 placeholder email
  addresses inside public replay prompts. Known limit logged: the table ranges are agreed by two model labs and
  are not hand reviewed; the participant hand checks the 60 name sample.
- 2026-12-06, scenes at scale (Claude's choices, fixed before the jobs ran): tasks are the 4,012 in-scope DROID
  task labels that are not a sentence of the test set, the fresh set, set A or set B (99 ball tasks left out by
  the parser), filled to 6,000 with 1,988 generated items for new objects (seed 20261207, `--any_list`, every item
  a name outside the training list). Answers through the eval command with `--fast_donors`, batch 16 and few-shot
  batch 8 to keep the cost down. A scene is "verified" when it passes stage 1, the stage 2 checks that need no
  size reference and stage 3. Stage 4 is reported as its own column. Files go to the private dataset repo under
  `scenes_v0/`.
- 2026-12-06, outcome. Scenes at scale: 6,000 scenes built; stage 1 5,967; stage 2 without a size reference
  5,826; stage 3 5,957; verified 5,826 (97.1 percent); stage 4 5,383 of 5,482 judged (98.2 percent; 344 verified
  pen, pencil, straw and chopstick scenes get no verdict). 2.60 H200 hours; about 14.20 dollars; about 0.0024
  dollars per verified scene (`scenespec/results/scenes_at_scale_v0.json`).
- 2026-12-06, outcome. Bigger leaderboard (`scenespec/results/leaderboard_v2.json`, table in NOTES.md). Smaller
  models: gpt-6.2-sol (default effort) and grok-4.3. Nebius Token Factory: DeepSeek-V4-Pro, Kimi-K3.1-Pro,
  GLM-5.4, Nemotron-3-Ultra and muse-spark-open at low reasoning effort, on dev and on a fixed 150-item subsample
  of the generated items only; set A and the full 1,000 items did not fit the 25 dollar cap. `nebius` added to
  `partner_tracks` with one line in `partner.used`. Money by the ledger: OpenAI 70.06 (cap 90), xAI 49.06 (cap
  60), Nebius 23.52 (cap 25; at most about 1 more for requests that timed out and are not in the ledger).
- 2026-12-06, outcome. Ministral 3 8B preparation (`scenespec/results/trial_second_v1.json`; one code fence
  removed from every Ministral answer with `--strip_code_fence`, off by default; no Gemma number changes and no
  saved Gemma answer holds a fence). Dev 257 / set A 210: base plain 25 / 11; base few-shot v0 55 / 40; seed 0
  alone 156 / 53, self-splice 162 / 71, donor vote 178 / 81; seed 1 alone 159 / 55, self-splice 165 / 78, donor
  vote 174 / 79. The vote has three donors: Ministral's chat template has no thinking mode. General checks (MMLU
  1,000, GSM8K 300, IFEval 200, tool calls 200): base 692, 227, 107, 162; seed 0 679, 215, 114, 161; seed 1 678,
  183, 93, 157. About 11.13 dollars of the 25. No branch and no manifest for it.
- 2026-12-06, money for the block. Modal: 44.33 dollars by the billing summary (43.86 to 88.19; cap 90), balance
  about 141.81. OpenAI 70.06 by the ledger (cap 90). xAI 49.06 (cap 60). Nebius 23.52 by the ledger, at most about
  1 more not in the ledger (cap 25). Hugging Face 0. Firecrawl 0.

## 2026-12-06, night

Block of December 6, night (reply to the report at d38512aa). Logged before any score of this block exists.

- **Deadline: December 13, 11:59 PM Pacific**, confirmed by the participant today on the guide page How to submit
  and in the FAQ. The December 10 line at the top of the manifest is old template text; the template comments
  stay as they are.
- **The official entry changes to the three fast donors:** few-shot, the adapter at strength 0.5 and the direct
  question. Reason: on 1,000 generated items with 500 unseen names the four donor vote took 137 minutes, over the
  2 hour limit, and the judges choose how many fresh items they make. The fast donors score the same on all three
  sets (dev 214 against 213, set A 156 against 157, generated 654 against 653) in under a third of the time. The
  thinking donor stays behind its own flag, off by default.
- **Hand check of the 60 table names (the participant):** sizes are plausible for about 55. Barrel lid is clearly
  wrong. Food jar, keytop, take-up and patchcord are unclear. About 8 names are too big to pick up with one hand
  (javelin, skateboard and others); the supported test already removes those. The table is good enough to
  generate items from and to train on.
- **Card drafts:** read by the participant; they stand as drafts. The licenses marked "to check" must be confirmed
  before anything is published.
- **Ministral is not an entry yet.** Both seeds lost general ability (GSM8K 4 points under base on seed 0, about
  15 on seed 1). One retry, lowest priority: one change only, three times as many replay rows from the same
  public sources, answered by base Ministral; two seeds; the four general checks; dev and set A with the three
  donor vote. **Rule: it is ready for an entry only if, on both seeds, tool use is within 1 point of base or
  better and no other check is more than 2 points below base, and the mean dev score with the vote is 170 or
  more.** Stop at 12 dollars on Modal. No branch and no manifest.
- **Fast donors official:** the eval command prints adapter alone, self-splice, vote; the last line is the judged
  score. Dev through the eval command on Modal; set A and the 1,000 generated items from saved answers, labeled
  as such. Manifest, SUBMISSION.md, notes, limitations and both card drafts updated; `final_review` stays false.
  Clean branch rebuilt, one clean rerun on dev. The generator's default `--n` becomes 300.
- **Size skill experiment, v12. It replaces the official adapter only by the rule below.**
  - **Name split, before any row is built.** Held-out part: every table name the generator's default unseen
    bucket can draw, every table name that shares a head word or synset with one of them, and a random 15 percent
    of all other table names, seed 20261206. Held-out names never appear in any training row. From now on the
    generator's unseen bucket draws only held-out names. Training part: all other table names.
  - **New rows, added to the v11 rows.** Size rows: one per training-part name; the prompt is the direct size
    question exactly as the donor asks it, the answer is the table's typical size in the format the donor parser
    reads. Scene rows for training-part names that pass the supported test, built on CPU with no model: a real
    training row with the new name swapped in and an object size inside its table range, kept only if the full
    checker passes it against the table range; only sentence templates that already exist in training; at most 2
    rows per name and 6,000 in total. More replay rows, made as for v11, so replay stays at 10 percent or more.
  - Two seeds with the v11 settings.
  - **Candidates, fixed before any score.** A: the v12 adapter alone. B: the v12 adapter with an all tuned vote:
    for names not among its scene row names, the object size is the per rank median of its own full strength
    size, its strength 0.5 size and its own answer to the direct size question, followed by the same splice,
    check and chain. For information only: v12 with the current fast donors.
  - **Rule. One try.** A candidate passes when, on the mean of the two seeds, all of these hold: generated unseen
    bucket 255 or more of 500, generated seen bucket 430 or more of 500, set A 164 or more of 210, dev 212 or
    more of 257. If both pass, A is taken because it is simpler. Then the four general checks must pass on both
    seeds: tool use within 1 point of base or better, and no other check more than 2 points below base.
  - Dev, set A and the 1,000 generated items are scored through the eval command's own path on Modal. Whatever
    the outcome, the manifest is not touched; the participant decides.
- **Live demo, private:** a Modal web endpoint with a neutral app name (one task sentence in; spec, check results,
  picture, clip when stage 4 passes, MuJoCo file out; scales to zero, one container at most), a small page for a
  private Hugging Face Space, and real next to sim for about 10 DROID tasks if it is cheap. Stop at 15 dollars.
- Caps for this block: Modal 65 dollars, OpenAI 5 dollars. xAI, Nebius and Hugging Face 0.
- 2026-12-06, night, fixed before any v12 row or score (Claude's readings and choices):
  - `--donor_vote` now means the three fast donors; the thinking donor is `--think_donor`; `--fast_donors` stays
    as another name for `--donor_vote`. The official eval command text is unchanged.
  - Split: the 146 v3u training names are already in the v11 rows and stay in the training part; the 15 percent
    is drawn from the other names that are neither drawn by the unseen bucket nor close to one.
  - Scene rows: kept on checker stages 1 to 3 against the table range; stage 4 is recorded and not required, so
    thin objects are not filtered out of the sizes. Row 1 of a name has the table's typical size; row 2 a size
    drawn on a log scale between the typical size and the range ends, rounded to the millimetre.
  - Size answer format: "L x W x H cm", largest first, one decimal.
  - Candidate B in the eval: `--tuned_vote`, with `--vote_names scenespec/data/train_names_v12.json` (the 2,934
    names with a scene row). The same names file is used for the information row with the fast donors.
  - The general checks run for both seeds whatever the score part gives, for the participant's decision.
- 2026-12-06, night, outcome. Fast donors official: the eval command on dev gives alone 194, self-splice 203,
  donor vote 214 in 948 s (`m_dev_f`); the clean rerun from a fresh clone of the rebuilt clean branch (713ed158)
  gives the same three scores in 950 s (`m_clean2`; 256 of 257 full-strength answers identical, all donor answers
  identical). From saved answers: set A 156, generated 654 (seen 439, unseen 215).
- 2026-12-06, night, outcome. v12 split: held-out 2,589 names (229 drawn by the default unseen bucket, 1,470 that
  share a head word or synset with one, 890 random), training part 5,186 (5,040 new, 146 v3u). The unseen bucket
  of the 1,000 generated items holds no training-part name, and the items are unchanged. Training set v12:
  20,679 rows (8,729 v11, 5,186 size rows, 5,463 scene rows for 2,788 new names, 1,301 new replay rows; replay
  10.9 percent).
- 2026-12-06, night, outcome. **v12 rule: not met. The official adapter stays v11 seed 0; the manifest is not
  touched.** Mean of two seeds (needed: generated unseen 255, generated seen 430, set A 164, dev 212). A, v12
  alone: 238.5, 447, 164.5, 194: misses generated unseen and dev. B, v12 with the all tuned vote: 263.5, 447, 175,
  206: misses dev (204 and 208). Information, v12 with the fast donors: 235, 447, 165.5, 216.5. General checks
  (MMLU 1,000, GSM8K 300, IFEval 200, tool 200; base 820, 293, 169, 166): seed 0 816, 293, 170, 166; seed 1 811,
  293, 170, 168; both pass the general rule (`scenespec/results/v12_v0.json`).
- 2026-12-06, night, outcome. Ministral retry (2,788 replay rows): rule not met. General checks: seed 0 686, 198,
  112, 159; seed 1 673, 140, 106, 160 (needed 672, 221, 103, 160). Dev with the three donor vote 178 and 183
  (mean 180.5). Set A not scored: the 12 dollar limit did not cover it. About 11.73 dollars.
- 2026-12-06, night, outcome. Live demo, private: Modal app `web-job` (one H100, one container at most, scales to
  zero) and a private static Space; cold start about 68 s, warm request 17 to 35 s, about 0.02 to 0.04 dollars a
  request; about 0.75 dollars spent (`scenespec/results/demo_v0.json`).
- 2026-12-06, night, money. Modal 44.15 dollars by the billing summary (88.19 to 132.34; cap 65), balance about
  97.66. OpenAI 0, xAI 0, Nebius 0, Hugging Face 0.
- 2026-12-06, late. Participant's decisions (block "December 6, late", reply to the report at 7c5a1f74):
  - **v12 rule not met; candidates A and B are closed.** The all tuned vote stays as a finding: it gains on new
    names and loses 8 on dev.
  - **One confirmation of v12 with the official method. This step was added after the v12 scores were seen.** The
    information row (v12 with the official method unchanged) was better than the current entry on all four sets on
    the mean of two seeds, and v12 passed the general checks on both seeds. It was not a named candidate (the
    participant's design mistake, in their words).
  - **The official method does not change again:** three fast donors, with the adapter at strength 0.5 as the only
    tuned donor.
  - **Ministral is closed.** Both tries failed the general check rule on GSM8K. No second entry. Its numbers stay
    as a result.
  - **v13 (below) is the last training experiment for the entry.** After it, only a model from the RL work can
    replace the adapter, under the rule already logged.
  - **Rule for the v12 confirmation, before any score. One try.** 1,000 new items, generator seed 20261208, default
    buckets (the unseen bucket holds only held-out names of the v12 split). v12 seed 0 replaces v11 seed 0 as the
    adapter only if, with the official method, it passes at least 15 more of these 1,000 items than v11 seed 0 and
    its seen bucket is not more than 5 below. Dev is already known: 213 for v12 seed 0 against 214. The eval command
    runs on Modal for base Gemma, v11 seed 0 and v12 seed 0. If the rule fails, v11 stays and the move is skipped.
  - **v13, the last training experiment, before any row or score.** Training set: the v12 set plus three kinds of
    rows built on CPU from the training part of the size table; held-out names stay out of every row. Range rows:
    one per training-part name, a question that asks for the smallest and largest typical size, answered with the
    table range. More scene rows: up to 6 per new name (v12: up to 2). Fit rows: scene rows where the object only
    just fits its container, up to 2,000. Replay rows stay at 10 percent or more. Two seeds, v11 settings. Scored
    with the official method on dev, set A and the 1,000 generated items of seed 20261206; the adapter alone is
    reported for information.
  - **v13 rule. One try.** v13 goes forward only if, on the mean of two seeds with the official method, all hold:
    dev 214 or more, generated seen 442 or more, generated unseen 250 or more, set A 170 or more. Only then: the four
    general checks on both seeds, same bar as before, and v13 seed 0 on the new items of seed 20261208; it replaces
    the adapter standing after the v12 confirmation only if it passes at least 15 more of those items. The manifest
    is not touched for v13; the participant decides. Stop at 25 dollars.
  - Demo, still private: a refused request must not wake the GPU (a CPU check in front), precomputed examples, a
    daily cap, a short idle window, a cheaper GPU if it fits. Stop at 5 dollars. A data-only folder of material for
    the writeup.
  - Caps for this block: Modal 55 dollars. OpenAI, xAI, Nebius and Hugging Face 0.
- 2026-12-06, late, fixed before any v13 row or score, and before any score on the new items (Claude's readings and
  choices):
  - Official method for v12 in the confirmation: the eval command with `--vote_names
    scenespec/data/train_names_v12.json` (the names with a scene row in the v12 set), as in the information row;
    v11 keeps the default names file. All three jobs on one H200, the eval command's own path.
  - **The range question, written once:**
    "What are the smallest and the largest typical real-life size of this object: {object}" / blank line / "It is a
    small item on a table that a robot arm picks up. If it is an animal or a vehicle, it is a toy." / blank line /
    "Answer with two lines and nothing else, in this form:" / "smallest: L x W x H cm" / "largest: L x W x H cm" /
    "where L, W and H are the length, width and height in centimetres, as numbers."
    The answer is the table range (the scorer's range for the name), each line largest extent first, in the number
    format of the size rows.
  - More scene rows: rows 1 and 2 of a name are the v12 rows, unchanged. Rows 3 to 6 are built as v12's second row
    (a size drawn inside the table range, a new target and relation slot per row, the full checker on stages 1 to 3
    against the table range), from up to 48 training sentences per name. **A cap on their total, set from the
    25 dollar limit before any row is built: 9,000 new scene rows** (v12's rule had a cap of 6,000 for the same
    reason); under the cap, a name's third row goes before any name's fourth row.
  - Fit rows: for a name with a scene row and a training sentence with a container, where the name's typical size
    does not fit the container of that row but some size in its table range does: the object gets the largest size
    that fits, found by shrinking the typical size toward the low end of the range in steps of 2 percent, kept only
    if the full checker passes (stages 1 to 3). One per name, at most 2,000. Only names that already have a scene
    row, so the names file of the vote stays `train_names_v12.json`.
  - Replay: new prompts drawn as for v12 (seed 20261207, none shared with the v11 or v12 replay rows or a check
    set), answered by base Gemma, the same filters, until replay is 10 percent or more.
  - **Scoring v13 within the 25 dollars.** The base model's donor answers (few-shot and direct size question) do
    not depend on the adapter, and the names that need them are the same as for v12. The v13 jobs therefore generate
    only the adapter's answers (full strength and strength 0.5: the eval command with `--self_splice --out`), and the
    donor vote is then scored on the Mac with the eval command's `--answers` path, taking the base donor answers
    saved by the v12 seed 0 jobs for the same tasks. Checked before any v13 score: this path must reproduce the v12
    seed 0 scores from its own saved answers, and the base donor answers saved by the two v12 seeds must be the same
    texts. Training and these jobs run on an H100 (56 GB peak in training; 4.29 against 4.99 dollars an hour).
  - If the v13 rule passes and the remaining steps do not fit under 25 dollars, the general checks go first and the
    rest is reported as not run.
- 2026-12-06, late, outcome. **v12 confirmation: rule met. The adapter becomes v12 seed 0.** 1,000 new items, seed
  20261208 (unseen bucket: 500 of 500 held-out names of the v12 split; the same 229 unseen names as the seed
  20261206 items, no sentence shared). From the eval command on Modal, passed of 1,000 (seen / unseen of 500): base
  Gemma 156 (110 / 46); v11 seed 0 alone 632 (440 / 192), self-splice 653 (440 / 213), official method 662
  (440 / 222); v12 seed 0 alone 686 (444 / 242), self-splice 676 (444 / 232), official method 679 (444 / 235).
  Difference with the official method: 17, needed 15; seen bucket 444 against 440
  (`scenespec/results/confirm_v12_v0.json`). The move of the entry follows.
- 2026-12-06, late, before any v13 score. v13 training set: 38,641 rows (20,679 v12 rows, 5,186 range rows, 9,000 new
  scene rows of 10,913 built, 1,885 fit rows, 1,891 new replay rows; replay 4,154 rows, 10.8 percent; no held-out
  name in any row). The names file of the vote is unchanged.
- 2026-12-06, late, before any v13 score (Claude's choice, forced by the 25 dollar limit). **My estimate of the v13
  training time was wrong.** I assumed 0.15 s a row as on the H200; on the H100 the two jobs run at 2.59 steps a
  second, about 7,460 s each for 38,641 rows (0.19 s a row), against 5,800 s estimated. The replay answers also took
  2,263 s (about 2.9 dollars) against about 2.2 estimated. The plan as launched (training, then the adapter's
  answers on dev, set A and the 1,000 generated items, both seeds) would cost about 28.8 dollars. To stay under 25:
  the jobs run through training, dev and set A, and are stopped when both seeds' set A answers are saved (about
  24.7 to 24.9 dollars in all). The donor vote on dev and set A is then scored on the Mac as logged. If the mean of
  two seeds already misses the rule on dev (214) or set A (170), the rule is not met and the generated items are
  not run. If both pass, the generated items (about 4.5 dollars more) are not run without the participant's go.
- 2026-12-07, outcome. Move to v12 seed 0, checks. Clean rerun on dev from a fresh clone of the rebuilt clean branch
  (e7b3b96c, cut at be23ae50; `m_clean3`, 786.6 s): alone 192, self-splice 203, donor vote 213, every answer the
  same text as the submitted run (257 of 257 full strength, 157 of 157 for each donor). Retrain rehearsal from the
  same clone with run.command (`m_re2`, training 3,186.9 s, 20,679 rows): 189, 210, 221; 73 of 257 full-strength
  answers are the same text; 10 tasks change between pass and fail with the donor vote
  (`scenespec/results/rehearsal_v12_v0.json`). The demo answers with v12 seed 0.
- 2026-12-07, outcome. **v13 rule: not met.** Training set 38,641 rows; training 7,399.5 s (seed 0) and 6,291.1 s
  (seed 1) on one H100 each. Official method, seed 0 / seed 1 / mean: dev 219 / 222 / 220.5 (needed 214: passes);
  set A 168 / 170 / 169 (needed 170: misses by 1). Adapter alone: dev 193 / 203, set A 159 / 161. Self-splice: dev
  208 / 209, set A 172 / 173. The generated items, the general checks and the run on the new items were not run
  (`scenespec/results/v13_v0.json`). About 23.8 dollars of the 25.
- 2026-12-07, money for the block of December 6 late. Modal 41.65 dollars by the billing summary (132.11 to 173.76;
  cap 55), balance about 56.24. OpenAI, xAI, Nebius, Hugging Face 0.
- 2026-12-07. Participant's decisions (block "December 7", reply to the report at 7b51b13b):
  - **v12 seed 0 is the entry,** confirmed by the rule on the new items: 679 against 662.
  - **v13 is closed.** The rule was not met: set A averaged 169 where 170 was needed. The generated items are not
    run for v13. Its numbers stay as a result.
  - **Training for the entry is finished.** Only a model from the RL work can replace the adapter, under the rule
    already logged.
  - The demo's limit is 25 live requests a day.
  - **Hard limits for this block:** no change to spec v0, the judged eval command, the manifest numbers, the
    official adapter, or any v0 data file. Everything new lives in its own files and folders. The two extensions
    below stop on Tuesday December 8 at 6 PM Central, scored or not.
  - Caps: Modal 26 dollars, OpenAI 15 dollars; xAI, Nebius and Hugging Face 0. At least 30 dollars stay on Modal
    after this block.
  - **Extension 1, multi-object attempt (up to 14 dollars on Modal, 15 on OpenAI; the entry is not touched).** Spec
    v1: 2 to 4 named box objects with the v0 object fields, one target as in v0, and a field that says which
    objects go to the target (one or two; the rest are clutter and stay). Checker v1: stage 1 strict JSON and
    bounds; stage 2 every object's size in its range, no two objects overlap, nothing overlaps the target at the
    start, each task object fits the target, two task objects fit it together; stage 3 the scene compiles and
    everything settles; stage 4, reported apart, the scripted arm does each pick in order. Sentences from a small
    grammar, two kinds (clutter, two object), kept only if the parser reads them. About 6,000 training rows built
    with no model from verified single object scenes, training names only. One adapter, one seed, on the official
    training set plus the v1 rows, in its own folder of the private checkpoint repo. Test set v1: 300 generated
    items, half with training names only and half with a held-out name from the generator's unseen pool, balanced
    over the two kinds. Scored: base plain, base few-shot (the v1 format rules and three verified examples), the
    tuned adapter; sol and grok with the same few-shot prompt for context. The new adapter on dev in the v0 format,
    for information. Six scenes as pictures and one clip.
    **Rule, before any score: the extension is worth showing only if the tuned adapter beats base Gemma with the
    few-shot v1 prompt by 20 points or more on the 300 items.**
  - **Extension 2, policy test (up to 12 dollars on Modal; no other paid calls; the entry is not touched).** Scale
    run scenes where stage 4 passes; the scripted controller is replayed and every control step recorded (state:
    gripper pose and opening, object pose and size, target pose and size; action: the next gripper pose and the
    open or close command), on Modal CPU. Split by object name: test set one 500 scenes with names in no training
    scene, test set two 300 scenes with training names in new layouts. One small network, behavior cloning, no
    camera, closed loop in MuJoCo at test time. Trained on 50, 200, 1,000 and all training scenes, two seeds each.
    Success is the stage 4 test; the scripted controller on the same scenes is the ceiling. If time allows, a
    yield comparison from the same 2,000 task sentences (base plain, base with examples, our model).
    **Rule, before any score: the result is worth showing only if the policy trained on all scenes succeeds on
    half or more of test set one, and beats the 50 scene policy there by 15 points or more.**
- 2026-12-07, policy test, fixed before any policy success number exists (Claude's choices; the rule is the
  participant's, logged above):
  - **Scenes.** The 5,383 scale-run scenes whose stage 4 passed (written by the v11 seed 0 adapter with the fast
    donors, 2026-12-06). **Split by object name** (`scenespec/policy/split.py`, hash order): test set one 500 scenes
    of 472 names that are in no training scene (names with more than 5 scenes stay training names); test set two
    300 scenes of 84 training names whose scene spec is the spec of no training scene; training 4,583 scenes of
    1,579 names. The subsets of 50, 200 and 1,000 are the first training scenes in hash order, nested; "all" is
    the 4,583.
  - **Recordings.** The scripted controller (`scenespec/controller.py`, unchanged) is replayed in each scene on
    Modal CPU and every control frame is recorded (15 a second, 216 pairs a scene). State, 24 numbers read from the
    simulator: fingertip position, cos and sin of twice its yaw, gripper opening; object position, cos and sin of
    twice its yaw, its up axis, its size; target xy, half-width, height, container flag, round flag; object minus
    fingertip. Action, 6 numbers: the controller's next commanded fingertip position, cos and sin of twice the
    commanded yaw, and close (0 or 1). The gripper is symmetric, so yaw is used modulo half a turn. No time or
    frame index, no earlier action and nothing of the scripted plan is in the state.
  - **Policy.** One network: 28 inputs (the state plus target minus fingertip xy and target minus object xy),
    three hidden layers of 256 with ReLU, 6 outputs. It predicts the commanded position as an offset from the
    fingertip. Inputs and regression outputs are normalised with the mean and standard deviation of that policy's
    own training scenes. Loss: mean squared error on the offset and the yaw pair, binary cross entropy on close.
    Adam, learning rate 1e-3 with a cosine decay, batch 512, 30,000 steps for every training size. Seeds 0 and 1
    set the initial weights and the batch order; the subsets are the same for both seeds. No camera.
  - **Closed loop.** The episode starts from the scripted controller's own start (its joint angles for its first
    frame, gripper already turned to the object's yaw, as in every recording). Each control frame the policy reads
    the state and commands the next fingertip pose and the gripper; a low-level layer turns the pose into joint
    targets by inverse kinematics from the last joint target (a commanded jump is cut to 5 cm a frame; close is
    the output above 0.5; the gripper moves at the scripted speed). Length: 1.25 times the scripted episode.
  - **Success: the stage 4 test.** Object lifted (more than 2 cm at some frame), carried (lifted while closer to
    the target than half its start distance), goal reached by the checker's own placement test at the end,
    released (no robot contact at the end), at rest. The scripted controller reads lifted and carried at fixed
    frames of its plan; a policy has no such frames, so they are read over the whole episode.
  - **Ceiling.** The test scenes were chosen among scenes where the scripted controller succeeded, so its success
    on them is 100 percent by selection (confirmed by the replay). Without that filter the scripted controller
    passes 5,383 of the 5,482 scale-run scenes stage 4 judges; no scene of a test-one name failed it.
  - **One try on the test sets.** The pipeline is checked first on a validation part: 100 training scenes outside
    the 1,000 subset, with the 1,000 scene policy of seed 0. Any change made after looking at validation is logged
    before the test sets are run. The test sets are run once, for all eight policies.
  - Where it runs: recordings and closed-loop tests on Modal CPU (app `cpu-job`); the network trains on the Mac
    (minutes on its own processor, no GPU job). Estimated Modal cost under 2 dollars.
  - Yield comparison (step 8): decided after the main result, within the 12 dollars; its design is logged first.
- 2026-12-07, fixed before any v1 row is scored by a model and before the v1 test items exist (Claude's readings and
  choices for extension 1; all code under `scenespec/multi/`):
  - **Spec v1:** `{"version": 1, "objects": [2 to 4 of {"name", "shape": "box", "size_m", "xy_m", "yaw_rad"}],
    "target": as v0, "task_objects": [1 or 2 names]}`, the same bounds as v0; names are distinct and each task name
    is an object. An object's name is the name the sentence gives it.
  - **Checker v1.** Stage 1: strict JSON, keys, bounds. Stage 2, all must hold: the object names equal the
    sentence's; the task names equal the sentence's (order free); target kind matches the relation; each task
    object's width is at most the gripper limit; every object's size is in its range and the target's too; no two
    footprints closer than 0.01 m (rectangles at their yaw); every object clear of the target by the v0 start gap;
    each task object fits the target by the v0 rule; two task objects fit together: set down side by side at
    their own yaw with 0.01 m between them, along x or y, both inside the container's clearance (round: all
    corners inside the inner radius) or, on a surface, both centres at least 0.01 m inside the edge. Stage 3: the
    v0 compiler with the other objects as its free extra boxes; the v0 integrity, penetration, settle and rest
    thresholds applied to every object; no object in the goal at the start or at rest. Stage 4, apart: the v0
    scripted path once per task object in the spec's order, each set down at its place; lifted, carried, in the
    goal, released and at rest for every task object, and no clutter object moved more than 0.03 m.
    `passed` is stages 1 to 3, as in v0.
  - **Sentences:** clutter: one of three lead-ins that list the objects ("On the table there are ...", "The table
    holds ...", "There are ... on the table"), then one v0-form task. Two object: "<place> the A and the B <in|on>
    the T" or "<pick> the A and the B ... <place> them <in|on> the T". A clutter task has 2 to 4 objects and one
    task object; a two object task has exactly the two named objects (no clutter: the sentence names none).
  - **Training rows:** base rows are verified v0 training rows whose object phrase is the name itself (v3u rows
    and v12 scene rows); added objects take a size and yaw from one of their own verified rows and a random free
    place (built with 0.02 m between footprints); about 3,000 rows of each kind, seed 20261207; kept only if
    checker v1 passes stages 1 to 3. Training set: the official v12 rows plus the v1 rows; one seed (0), the v11
    settings, length limit raised only if a v1 row does not fit.
  - **The v1 prompt** (`scenespec/multi/prompt.py`) is written once, today. The few-shot prompt for base Gemma, sol
    and grok is the same prompt with three verified v1 training rows in front as solved examples (one clutter task
    into a container, one two object task onto a surface, one two object task into a container), in one user turn.
  - **Test set v1:** `scenespec.multi.make_items`, seed 20261209, 300 items: 75 in each cell of (training names
    only, one held-out name) x (clutter, two object). Training names: names with a scene row in the official
    training set. The held-out name comes from the generator's unseen pool; it is a task object in every two
    object item and in every other clutter item. Same grammar as the training rows (the grammar is small by
    design); no test sentence equals a v1 training sentence. Size ranges as for generated v0 items.
  - **Scoring:** one greedy answer per item, at most 512 new tokens, thinking off; passed = checker v1 stages 1 to
    3. The rule compares the tuned adapter with the plain v1 prompt against base Gemma with the few-shot v1 prompt,
    in points of 300. Model answers come from `scenespec/infer_plain.py --prompts` on Modal and are scored on the
    Mac. No donor vote in v1.
  - **grok cannot be scored in this block:** the xAI cap is 0. sol runs on OpenAI (cap 15). Reported as blocked.
- 2026-12-07, policy test, change made on the validation part, logged before any test set is run (Claude's
  choice). Recordings: 5,383 scenes on Modal CPU, the scripted controller succeeded in all of them, 1,162,728
  state and action pairs. The first design (every recorded frame) passed 56 of the 100 validation scenes with the
  1,000 scene policy of seed 0: the policy stalled at the scripted controller's waits (it waits a fixed time for the
  arm to arrive before the fingers move, and a state with no clock and no velocity cannot tell the last frame of a
  wait from the first). **Change: idle frames are left out of training.** A frame is idle when its command (pose
  and close) repeats the frame before and the gripper opening did not change; 863,736 pairs remain. A first form of
  the rule, which also asked that the arm and the object had stopped, gave 73 of 100; the final form gives 93 of
  100. The state, the action, the network, the training settings and the success test are unchanged. No test set
  scene was run for any of this. The eight policies are now trained and both test sets are run once.
- 2026-12-07. Participant's add-on, received while the v1 adapter was training and before any score of the tuned v1
  adapter or of base Gemma on test set v1 existed (sol with the few-shot prompt was already scored: 122 of 300).
  **Self-improvement rounds, an extension. Runs only if the multi-object rule passes.** Deadline Wednesday December
  9, noon Central. The entry is not touched. Hugging Face Jobs, cap 22 dollars; no Modal GPU for it. Round 0 is the
  multi-object adapter. One round: 4,000 new multi-object tasks from a new seed, training-part names only, none
  matching a test set v1 item; the current adapter writes one answer per task; checker v1 keeps the answers that
  pass stages 1 to 3; the kept answers are added to the training set and a new adapter is trained from the base
  model on everything. Two rounds. Rounds 0, 1 and 2 are scored on the fixed 300 item test set v1, which is never
  used for training; the share of generated answers that pass is reported per round. No human label and no teacher
  model is used inside the loop; the size ranges the checker uses come from the size table. One chart of the three
  rounds goes in the writeup folder.
  **Rule, before any score: self-improvement is shown only if round 2 beats round 0 by 5 points or more on the
  test set.**
- 2026-12-07, outcome. **Policy test rule: not met.** Both test sets run once on Modal CPU, percent of scenes where
  the learned policy passes the stage 4 test, seed 0 / seed 1 / mean. Test set one (500 scenes, names in no training
  scene): 50 scenes 60.2 / 71.8 / 66.0; 200 scenes 75.2 / 77.8 / 76.5; 1,000 scenes 82.6 / 75.4 / 79.0; all 4,583
  scenes 79.0 / 80.2 / 79.6. Test set two (300 scenes, training names): 57.7 / 68.3 / 63.0; 75.7 / 79.7 / 77.7;
  88.7 / 86.0 / 87.3; 89.0 / 92.0 / 90.5. The all-scenes policy passes half or more of test set one (79.6), but
  beats the 50 scene policy there by 13.6 points on the mean of two seeds (18.8 for seed 0, 8.4 for seed 1), under
  the 15 needed. The scripted controller on the same scenes: 100 percent by selection
  (`scenespec/results/policy_v0.json`, chart `competition/writeup_material/10_policy_success.png`, clip
  `scenespec/media/policy_v0_clip.mp4`).
- 2026-12-07, policy test, yield comparison (step 8), fixed before any of its numbers exist (Claude's choices):
  - **Sentences.** 2,000 task sentences of the scale run (`scenespec/policy/yield_tasks_v0.jsonl`): the first 2,000
    in hash order among all scale-run tasks whose object name is not a name of test set one, whatever their checks
    gave.
  - **Three systems, one answer per sentence.** Base Gemma with the plain prompt; base Gemma with the few-shot
    prompt (`fewshot_v0.jsonl`, the examples the donor uses); our model: the scale run's own answers for these
    sentences (the v11 seed 0 adapter with the fast donors; not regenerated with v12, to save about 7 dollars).
  - **Usable recording.** The answer passes stage 1, the stage 2 checks that need no size reference and stage 3, and
    the scripted controller does the task (stage 4): the scale run's own check. A name stage 4 gives no verdict on
    yields no recording for any system.
  - **One policy per pile.** The same network and settings, seed 0, on every usable recording of the pile (idle
    frames left out), tested closed loop on test set one (500 scenes, run once). Test set one was written by our
    model, which favours its pile; this is stated with the result. Information only: no rule.
  - Cost estimate: base Gemma on 2,000 sentences twice (plain and few-shot) on one H100, about 3,900 s, about 4.65
    dollars; checks and recordings on Modal CPU under 0.20 dollars.
- 2026-12-07, outcome. Policy test, yield comparison (information only). The same 2,000 task sentences, usable
  recordings, and success on test set one of one policy per pile (seed 0, run once): base Gemma with the plain
  prompt 1,091 recordings, 58 of 500 (11.6 percent); base Gemma with the few-shot prompt 1,563 recordings, 318 of
  500 (63.6); our model (the scale run's answers, v11 seed 0 with the fast donors) 1,773 recordings, 395 of 500
  (79.0). The usable test has no size reference, and test set one was written by our model
  (`scenespec/results/policy_v0.json`, `competition/writeup_material/10_policy_yield.md`). Policy test spend on
  Modal: about 4.7 dollars of the 12 (one H100 job of 3,067.8 s, about 3.66; CPU jobs about 1).
- 2026-12-07, outcome. **Multi-object extension: rule met.** 300 test items, passed on checker v1 stages 1 to 3:
  base Gemma plain 1 (0.3 percent), base Gemma with the few-shot v1 prompt 6 (2.0), the tuned adapter 168 (56.0),
  sol with the few-shot prompt 122 (40.7). Tuned against base few-shot: 54 points, 20 needed. Tuned by cell: clutter
  79 of 150, two object 89 of 150; training names only 115 of 150, with a held-out name 53 of 150. Stage 4 among the
  passed: tuned 134, sol 108, base few-shot 6. The new adapter on dev in the v0 format, official method: 198, 212,
  220 (the entry: 192, 203, 213). Training 5,071.9 s on one H200, 26,679 rows. grok not run (xAI cap 0)
  (`scenespec/results/multi_v1_v0.json`). The self-improvement add-on therefore runs.
- 2026-12-07, outcome (the fork's work; its design blocks are above). **Policy test: rule not met.** All-scenes
  policy 79.6 percent on test set one (half or more: yes); gain over the 50 scene policy 13.6 points on the mean of
  two seeds (18.8 and 8.4), 15 needed (`scenespec/results/policy_v0.json`).
- 2026-12-07, fixed before any round is generated or scored (Claude's choices for the self-improvement rounds; code
  `scenespec/multi/loop.py`):
  - Tasks: 4,000 a round (2,000 clutter, 2,000 two object), seeds 20261210 (round 1) and 20261211 (round 2), names
    from the training pool only (names with a scene row in the official set), the same grammar. A task is dropped
    if its sentence equals a test item's, a v1 training row's or an earlier round's, or if its kind, object names,
    task names, target and relation all equal a test item's.
  - Answers: the round's adapter, the plain v1 prompt, one greedy answer, at most 512 new tokens, batch 64 with
    prompts of like length together.
  - Kept: checker v1 stages 1 to 3. **Object size ranges in the loop come from the size table only** (also for the
    146 names that have a hand-reviewed range elsewhere). The ranges of the target words (bowl, plate, ...) are the
    ones on file; those were reviewed by hand before this project step and are not labels of any loop item.
  - Training set of round r: the round 0 set (26,679 rows) plus the kept answers of rounds 1 to r; from the base
    model, seed 0, the same settings.
  - Scoring on the fixed test set v1: the plain v1 prompt, batch 32 with prompts of like length together. Round 0
    is answered again under this batching in the first job, so the three rounds are compared under one condition;
    its earlier score (168, batch 8) is reported too. The rule compares rounds 0 and 2 under the same batching.
  - Hugging Face Jobs, flavor h200 at 5.00 dollars an hour, three jobs: (1) round 0 adapter: test items and the
    round 1 tasks; (2) train round 1, then test items and the round 2 tasks; (3) train round 2, then test items.
    **Estimate: about 1,900 s, 7,900 s and 7,500 s, about 24 dollars in all, which is over the cap of 22.** Jobs 1
    and 2 (about 13.6 dollars) run now; job 3 runs only if the measured times put the total at 22 or under;
    otherwise it waits for the participant.
- 2026-12-07, policy test add-on (participant's request, relayed by the main thread), logged before any of its
  numbers exist. **A descriptive report with no pass or fail rule.** How the all-scenes policy does when a seed
  task is changed. CPU only on Modal, cap 2 dollars; the entry is not touched. Claude's design:
  - **Seeds.** 100 DROID task labels with a training name, scene verified and stage 4 passed in the scale run,
    taken from the policy test's test set two (150 such scenes; the policy did not train on them), the first 100 in
    hash order for which all three changed sentences can be built and a size range is on file (12 skipped for no
    range). 29 object names; 70 "in" and 30 "on".
  - **Changed sentences, one of each kind per seed** (`scenespec/policy/changes.py`, no model): new object: the
    seed sentence with a name of policy test set one swapped in (a name in no policy training scene, 100 different
    names, each with a range on file and able to fit the seed's target; 36 of them are also held out of the v12
    training set, 62 have a v12 scene row); new target: another target word of the same relation that the object
    can fit; new layout: the same object, target and relation in a reworded sentence from the generator's grammar.
    The model answers greedily, so the same sentence gives the same scene: a reworded sentence is the only source
    of a new layout, and it may leave the scene unchanged. Scenes whose spec equals the seed's are counted and
    the success is also given without them. No sentence repeats. 400 sentences with the seeds themselves.
  - **Who writes the scenes.** The official model (v12 seed 0 with the donor vote, the eval command) writes all
    400 scenes, the seeds included, so every scene of the report comes from one model. The policy was trained on
    scale-run scenes written by the v11 adapter. The seeds' own scale-run scenes (v11) are reported next to them
    from the policy test's saved rows.
  - **Kept and scored.** A scene is kept when it passes stage 1, the stage 2 checks that need no size reference
    and stage 3 (the scale run's check); dropped scenes are counted. In every kept scene: the two policies trained
    on all 4,583 scenes (seeds 0 and 1), closed loop as in the policy test, success by the stage 4 test; the
    scripted controller in the same scenes is the ceiling (not 100 by selection here).
  - Writing the 400 scenes needs the model on a GPU; that step waits for the participant's answer. Nothing was
    generated.
- 2026-12-07, midday. **Self-improvement rounds stopped by the participant ("stop the self improvement for now").**
  Hugging Face job 1 (`6b16eb46d4e4160c761b2e85`, h200) was cancelled after about 16 minutes (about 1.33 dollars).
  It had saved the round 0 adapter's answers to the test items under the new batching (`scenespec/results/hf/
  s0_test.json`, not scored); the round 1 answers were not finished and are lost. No round was trained. Nothing
  further runs for it until the participant says so. (The block below allows job 3 under a Hugging Face cap of 25;
  the stop came after it and stands.)
- 2026-12-07, midday. Participant's decisions (block "December 7, midday"):
  - Caps for this block: Modal 22 dollars, xAI 5 dollars; at least 17 dollars stay on Modal.
  - Policy add-on: the one short GPU job on Modal for the changed scenes is allowed (about 1 dollar).
  - grok runs with the few-shot v1 prompt on the 300 multi-object items and joins the table.
  - Policy test: the rule was not met, so no headline and no demo clip; the result stays in the writeup folder as
    it is (success table, the 13.6 point gain, the ceiling, the yield comparison with the policy score per pile).
  - **Multi-object test, overlap check.** The contamination report for the multi-object training rows against the
    300 test items: exact sentences, near duplicates, sentences equal to a training sentence with only the object
    names changed, and object name sets shared with training rows. **If test sentences share templates with the
    training rows, a second test of 300 items whose sentence templates appear in no training row is built; base
    few-shot and the tuned adapter are scored on it; both tests are reported; the second test is the one that
    counts.** (Logged before the second test exists or is scored.)
  - **Rule for promoting the multi-object adapter to the judged adapter, logged before any of these scores.** Dev
    is known: 198, 212, 220. Gates, with the official method in the v0 format: set A 164 or more of 210; the 1,000
    generated items of seed 20261208 669 or more, with the seen bucket at 439 or more; general checks: tool use
    within 1 point of base or better and no other check more than 2 points below base. If every gate passes: a
    retrain rehearsal from a clean copy with seed 0 must score 208 or more on dev with the vote and 150 or more of
    300 on the multi-object test. If the rehearsal passes too, the entry moves to this adapter (manifest, checkpoint
    repo with v12 in its own folder, training set in the private dataset repo and the large files list,
    SUBMISSION.md, notes, limitations, cards, RL_HANDOFF.md, the test run plan, clean branch and one clean rerun on
    dev, the v0 contamination report, the demo); final_review stays false. If any gate fails, v12 stays the entry
    and the multi-object adapter stays an extension. The judged eval command, the frozen test set and the v0
    generator do not change either way.
- 2026-12-07, midday, before any of those scores (Claude's readings and choices):
  - Gates: the eval command's own path on one Modal H200 with the multi-object adapter (`adapters/run-m1`) and the
    default names file (the v1 rows add no new name). General checks: MMLU 1,000, GSM8K 300, IFEval 200, tool 200 as
    for v12; bars: tool 164 or more of 200, MMLU 800, GSM8K 287, IFEval 165 (base 820, 293, 169, 166).
  - "Template" for the overlap check: the sentence in lower case with every object name and the target phrase
    replaced by placeholders (for a clutter sentence the list of objects is one placeholder per object).
  - Which multi-object test the rehearsal's 150 of 300 is read on: the second test if one is built (it is the one
    that counts), otherwise the first.
  - grok: `grok-4.7`, default effort, 2 and 6 dollars per million tokens as in the leaderboard runs; estimate about
    3 dollars for 300 prompts; stop line 4.5.
- 2026-12-07, midday. Participant: **the budget for grok (xAI) and OpenAI is unlimited** (said in chat, replacing the
  xAI cap of 5 and the OpenAI cap of 15). Cost estimates are still given before each paid call. grok with the
  few-shot v1 prompt runs at its default effort, as in the leaderboard runs: a trial of 6 prompts cost 0.229 dollars
  (about 11.5 for 300); a trial of 6 at low effort cost 0.078 and is not used.
- 2026-12-07, midday, before the second multi-object test is scored. Overlap of test set v1 with the 6,000 v1
  training rows: exact 0, near duplicates 0, equal with only the object names changed 21, **template shared with a
  training row 169 of 300**; same object name set 0; same task name set 49 (single task names of clutter items); a
  shared pair of names 2. So the second test is built and **is the one that counts**: `test_multi_v1b.jsonl`, seed
  20261212, the same cells (75 each), sentences from words no training row uses (three other lead-ins; place verbs
  insert, toss, throw; pick verbs remove, pick; joins ", and then" and ", and"), each sentence kept only if its
  template is the template of no training row. Its overlap: exact 0, near 0, names changed 0, template shared 0.
  Scored: base Gemma few-shot and the tuned adapter, as for the first test (batch 8, 512 new tokens), on one H100
  (about 1,320 s, about 1.6 dollars). The first test's rule outcome (54 points) stays as measured; the same
  comparison on the second test is reported beside it.
- 2026-12-07, midday. Participant: everything in the midday block is to be done, **so the self-improvement rounds
  resume** under the Hugging Face cap of 25 dollars (1.33 already spent on the cancelled job). Plan: job 1b, the
  round 0 adapter answers the 4,000 round 1 tasks (inference only, flavor a100-large at 2.50 dollars an hour, about
  2,500 s, about 1.75 dollars; the test answers of round 0 under the new batching were saved by the cancelled job);
  job 2 (h200, about 7,900 s, about 11 dollars) and job 3 (h200, about 7,500 s, about 10.4 dollars) as logged. Total
  about 24.5 dollars. Job 3 starts only if the measured times keep the total at 25 or under.
- 2026-12-07, midday. Participant: **start the retrain rehearsal now**, before the gates report (it saves about 85
  minutes; about 10 dollars of Modal are wasted if a gate fails). The rule is unchanged: the rehearsal only counts
  if every gate passes. The rehearsal trains from a fresh clone of the clean branch with seed 0, then runs the eval
  command on dev and answers the second multi-object test (the one that counts). For that the training set
  `scenespec/multi/data/sft_multi_v1.jsonl` goes to the private dataset repo and into the large files list now.
- 2026-12-07, outcome. grok-4.7 with the few-shot v1 prompt on the first multi-object test: 84 of 300 (clutter 35,
  two object 49; stage 4: 73); 13.75 dollars. (My stop line cut the first pass at 278 answers; the other 22 were
  asked in a second pass.)
- 2026-12-07, outcome. **Second multi-object test (the one that counts; templates in no training row):** tuned
  adapter 155 of 300 (51.7 percent; clutter 71, two object 84; training names 104, held-out name 51; stage 4: 125),
  base Gemma few-shot 14 (4.7; stage 4: 13). Difference 47 points; the first test gave 168 against 6 (54 points).
  The 20 point rule holds on both (`scenespec/results/multi_v1_v0.json`).
- 2026-12-07, outcome (the fork's work). Policy add-on, descriptive, no rule: kept scenes of 100 and policy mean
  success: seed task 98, 90.3 percent; reworded sentence 95, 91.6; same object, different target 93, 87.7; new
  object, same target 98, 75.5 (scripted controller 100, 100, 100 and 92.9). 35 of the 95 reworded sentences left
  the scene unchanged (`scenespec/results/policy_changes_v0.json`). About 1.12 dollars.
- 2026-12-07, outcome. **Promotion gates for the multi-object adapter: all pass** (job `m_gate`, 4,887.3 s, one
  H200). Set A, official method: 168 (needed 164; alone 171, self-splice 180). 1,000 generated items of seed
  20261208, official method: 690 (needed 669), seen bucket 452 (needed 439), unseen 238 (alone 687, self-splice
  702). General checks: MMLU 817 (bar 800), GSM8K 290 (287), IFEval 171 (165), tool use 164 (164)
  (`scenespec/results/general_check_multi_v1.json`). The rehearsal decides next.
- 2026-12-07, afternoon. **Self-improvement job 1b failed: my choice of the cheaper A100 was wrong.** The job
  (`6b16f30dee3e16bc21aff85f`, a100-large, batch 32) hit its 70 minute limit before the 4,000 answers were done
  and saved nothing: about 2.92 dollars lost. Hugging Face spend so far about 4.25 of 25. My estimate of the
  generation time (1,400 to 2,500 s) was also too low. Relaunch (job 1c): h200, batch 64, the 4,000 prompts in four
  parts of 1,000 so each part is saved as it finishes, 75 minute limit; estimate 2,000 to 3,500 s, 2.8 to 4.9
  dollars. With that, two full rounds no longer fit under 25 dollars (about 30 in all); one round fits. The
  participant is asked; job 2 trains round 1 either way.
- 2026-12-07, afternoon. Participant: **"just use whatever is left of Hugging Face"**: the 25 dollar cap on the
  self-improvement rounds is replaced by what is left on the Hugging Face account. Both rounds run (about 30
  dollars in all by my estimate, 4.25 spent). I cannot read the account balance from the command line; the billing
  page is the truth, and a job that cannot be paid for will fail to start.
- 2026-12-07, outcome. **Rehearsal of the multi-object adapter: passes.** From a fresh clone of the clean branch
  (9c3ce3e8, cut at a2a3ebac), seed 0, job `m_re3` (6,683.2 s; training 5,075.3 s, 26,679 rows): dev alone 196,
  self-splice 209, donor vote 223 (needed 208); second multi-object test 160 of 300 (needed 150; clutter 76, two
  object 84; stage 4: 128). The submitted adapter: dev 198, 212, 220; second test 155. **The entry moves to the
  multi-object adapter** (training set: the v12 rows plus the 6,000 v1 rows; seed 0; `adapters/run-m1`).
- 2026-12-07, afternoon. Participant: 19.59 dollars are left on Hugging Face; that covers one round, so **one round
  runs** and round 2 waits for funds; with one round the rule (round 2 against round 0) cannot be evaluated and is
  reported as undecided. Round 1 answers (job `6b170399d4e4160c761bc6a9`, h200, 51 minutes, about 4.25 dollars;
  about 730 s per 1,000 answers at batch 64): **2,664 of 4,000 kept (66.6 percent)**; clutter 1,252 of 2,000, two
  object 1,412 of 2,000; first failed check: object sizes 1,042, a task object does not fit 91, overlap 72.
  Training set of round 1: 29,343 rows. Job 2 (h200, about 7,150 s, about 9.9 dollars): train, then the first test
  (batch 32, like lengths together, as the saved round 0 answers) and the second test (batch 8, as round 0's 155).
  Before any round 1 score: both tests are reported; the second test is the one that counts, as logged.
- 2026-12-07, outcome. Clean rerun of the new entry on dev from a fresh clone of the rebuilt clean branch (fe85ce08,
  cut at e37ac552; `m_clean4`): alone 198, self-splice 212, donor vote 220; every answer the same text as the
  submitted run (257 of 257 full strength, 157 of 157 for each donor). The demo answers with the new adapter (file
  hash 7c2400fb806e in all six examples). The v0 contamination report with the new training set
  (`contamination_v2.json`) has the same counts as with v12; exact matches 0 in every set.
- 2026-12-07, outcome. Self-improvement, round 0 on the first test under the loop's batching (batch 32): 167 of 300
  (168 at batch 8).
- 2026-12-07, money so far in the blocks of December 7. Modal: 35.02 dollars by the billing summary (173.76 to
  208.78), balance about 21.22 (floor 17). OpenAI 2.24 (sol). xAI 13.75 (grok) plus 0.31 of trials. Hugging Face:
  about 8.5 so far (cancelled job 1.33, failed A100 job 2.92, round 1 answers 4.25); the round 1 training job is
  running (about 9.9).
- 2026-12-07, afternoon. Participant's decisions (block "December 7, afternoon", reply to the report at 2cbb75be):
  - **The multi-object adapter is the entry.** Every gate and the rehearsal passed.
  - **The multi-object number quoted is the second test:** 155 of 300 against 14 for base Gemma with examples.
  - **The official method stays the three donor vote,** although the self-splice alone scores higher on set A and
    on the new items. Reason: the vote is higher on dev, and the judged test set is built like dev. The note stays
    in the limitations.
  - The policy clip stays in the repo.
  - **Self-improvement stops after round 1.** Round 2 runs only if the participant says new credit has arrived. The
    rule stays undecided and is reported as undecided.
  - **GPU experiments for the entry are finished.** No new GPU job on Modal or Hugging Face in this block, except
    the round 1 training job already running. Caps: OpenAI 6 dollars, xAI 15 dollars, Modal CPU 2 dollars; the
    Modal floor of 17 dollars stays.
  - sol and grok are scored with the same few-shot v1 prompt on the second multi-object test, split by training
    names only and items with a held-out name. Estimates from the first test: sol about 2.3 dollars, grok about
    13.8 dollars (default effort, as before).
  - **A neutral test for the policy comparison, CPU only.** 500 scenes that no model wrote: object names in no
    policy training scene, sizes drawn inside the reference range on file for the name, targets from the reviewed
    target list with their sizes on file, positions drawn at random within the arm's reach where nothing overlaps;
    kept only if checker stages 1 to 3 pass; the scripted controller on them is the ceiling. **Logged before
    scoring: this neutral test is the one that counts for comparing the three scene writers. It is a descriptive
    report with no pass or fail rule.** The three policies of the yield comparison and the all scenes policy run on
    it, reported next to the numbers from test set one.
  - Self-improvement report: rounds 0 and 1 on both multi-object tests with the share of answers kept; one chart
    with the two points and a note that round 2 was not run. The writeup folder is refreshed; each table carries
    one line saying where its test scenes came from.
- 2026-12-07, outcome. **Self-improvement, one round; the rule is undecided (round 2 not run).** Round 1 adapter
  (29,343 rows, training 5,703.8 s; job `6b170fb2d4e4160c761c0aa6`, h200, 112 minutes, about 9.34 dollars). Passed
  of 300, round 0 then round 1: second test (the one that counts) 155 then 163 (clutter 71 then 73, two object 84
  then 90; training names 104 then 111, held-out name 51 then 52); first test under batch 32: 167 then 169. Kept
  answers: 2,664 of 4,000 (66.6 percent). For scale: the retrain of round 0 scored 160 on the second test, so two
  trainings of one recipe differ by 5 items there (`scenespec/results/multi_loop_v0.json`). Hugging Face spend for
  the rounds: about 17.84 dollars (1.33 cancelled, 2.92 lost on the A100, 4.25 answers, 9.34 training).
- 2026-12-07, outcome. gpt-6.2-sol with the few-shot v1 prompt on the second multi-object test: 119 of 300
  (training names 72 of 150, held-out name 47 of 150; stage 4: 107); 2.24 dollars.
- 2026-12-07, neutral policy test, design fixed before any policy score on it exists (Claude's choices; the
  decision that this test counts, and that it is a descriptive report with no rule, is logged above by the main
  thread). 500 test scenes that no model wrote (`scenespec/policy/neutral.py`, seed 20261209, one random stream per
  draw number). No GPU and no model call.
  - **Names.** Object names that are in no scale-run task sentence. Every policy training scene and all three yield
    piles come from scale-run sentences, so such a name is in no training scene of any policy tested here (checked
    against `scenespec/data/scale_tasks_v0.jsonl`). The name must have a size range on file
    (`scenespec/size_lookup.load_chain`: the reviewed files first, then the size table; the source of each kept
    scene is recorded), be supported by the scorer and read by the parser; the four names stage 4 gives no verdict
    on are left out. Pool: 2,898 names (79 with a reviewed range, 2,819 from the size table). Drawn without
    replacement, one name a draw.
  - **Sizes.** Each sorted extent log-uniform inside its range on file, cut to the spec's bounds, whole
    millimetres; the longest is the length and the other two are width and height in random order.
  - **Targets.** "in" or "on", half each; the target a word of the generator's container or surface list, uniform;
    its half-width and height uniform inside the ranges on file in the reviewed target list (the targets of
    `load_chain`), cut to the spec's bounds; round or square, half each.
  - **Yaw.** 0 for half the draws, uniform over the spec's range for the other half. All three scene writers write
    yaw 0 for 86 to 99.7 percent of their scenes, so a test with drawn yaw only would mostly measure a case no
    policy saw; the two halves are reported together and apart.
  - **Positions.** Object and target xy uniform over the spec's x and y bounds (the arm's reach as the spec states
    it), redrawn up to 50 times until the checker's start gap holds. No existing scene is read.
  - **Kept.** A draw is kept when the real v0 checker passes it on stages 1 to 3 with the size references. Draws
    go on, in draw order, until 500 are kept; the number drawn and the reasons for the others are reported. Nothing
    is filtered on stage 4.
  - **Ceiling.** The scripted controller's stage 4 result on the same 500 scenes; not 100 by selection here.
  - **Policies, each run once, closed loop as in the policy test:** the three policies of the yield comparison
    (base plain pile, base few-shot pile, our model's pile; seed 0, the saved weights) and the all scenes policy,
    seeds 0 and 1. Reported next to their test set one numbers (11.6, 63.6, 79.0; 79.0 and 80.2).
  - Where it runs: the draws and the checker on the Mac; the scripted controller and the policies on Modal CPU,
    under 0.10 dollars.
- 2026-12-07, outcome (the fork's work; its design block is above). **Neutral policy test, the one that counts for
  comparing the three scene writers; descriptive, no rule.** 660 scenes drawn with no model, 500 kept on checker
  stages 1 to 3 (500 different object names, none in any scale-run sentence; positions uniform over the spec's
  bounds; yaw 0 in 261 and drawn in 239). Success of 500: scripted controller 432 (86.4 percent, not filtered on
  stage 4); policy trained on base Gemma's scenes, plain prompt 60 (12.0); base Gemma few-shot 18 (3.6); our
  model's scenes, same 2,000 sentences 16 (3.2); our model's scenes, all 4,583: 34 (6.8, seed 0) and 23 (4.6, seed
  1). On test set one the same policies score 11.6, 63.6, 79.0, 79.0 and 80.2. With yaw drawn the policies trained
  on few-shot or tuned scenes pass 0 to 2 of 239. Reading by the fork: the scene writers place objects in narrow,
  repeated positions (our model: x 0.42 in 90 percent of scenes, yaw 0 in 97 percent), so positions drawn over the
  whole range are outside what any policy saw (`scenespec/results/policy_neutral_v0.json`). About 0.09 dollars.
- 2026-12-07, outcome. grok-4.7 with the few-shot v1 prompt on the second multi-object test: 78 of 300 (training
  names 48 of 150, held-out name 30 of 150; stage 4: 67). **Cost 15.22 dollars, 0.22 over the xAI cap of 15:** my
  guard stopped new calls at 14.40 but the 16 calls in flight finished. The run dropped its connection once at 142
  answers and was restarted from its cache. Second test, all four rows: base Gemma few-shot 14, the adapter 155,
  sol 119, grok 78.
- 2026-12-07, money for the afternoon block. OpenAI 2.24 (cap 6). xAI 15.22 (cap 15). Modal CPU 0.09 (cap 2); no
  GPU job started; balance about 21.41 by the billing summary (208.59). Hugging Face: the round 1 training job
  finished (9.34); about 17.84 for the rounds in all.
- 2026-12-07, evening. Participant's decisions (block "December 7, evening. Layout fix and a fair policy retest";
  CPU only on Modal, up to 3 dollars, no GPU job; deadline Tuesday December 8, 6 PM Central; the entry, the judged
  eval command and every v0 score stay unchanged):
  - **The claim that our scenes train a usable policy is withdrawn.** The neutral test is the one that counts.
  - The 66 and 80 percent on test set one are not quoted as a scaling result. They stay in the folder, labeled as
    measured on scenes our model laid out.
  - Self-improvement is reported as one round with a gain inside the noise. The rule stays undecided.
  - **Layout sampler,** a separate tool, not part of the judged eval: it takes a verified scene, keeps the object,
    its size and the target as the model wrote them, and redraws the positions and the yaw at random under the
    checker's own rules; a scene is kept only if it passes stages 1 to 3. One sameness table from saved answers
    (base Gemma plain, base few-shot, our model, sol, grok): the share of scenes with the most common object
    position and the share with yaw 0.
  - **Policy retest.** A second neutral test of 500 scenes with a new seed and new object names; **it is scored
    once, at the end, and its number is the one to quote** (logged before any score). The sampler is applied to the
    scale run scenes, the scripted arm is recorded again, policies are trained on 50, 200, 1,000 and all scenes,
    two seeds each, and scored on the first neutral test while working. Equal layouts for the three writers: the
    same sampler on the three piles of the yield comparison, one policy each. If the all scenes policy lands under
    70 percent: correction rounds with the scripted arm as the teacher (run the policy, ask the arm what it would
    do at each step, train on that), time box three hours. **This is a descriptive report with no pass or fail
    rule** (logged before scoring).
  - API only, caps OpenAI 12 and xAI 18 dollars: sol and grok with the few-shot prompt on the 1,000 items of seed
    20261208, so the comparison with the entry uses one set. (grok on the second multi-object test is already
    finished: 300 of 300 answers, 78 passed.)
- 2026-12-07, layout fix and policy retest, design fixed before any score of this block exists (Claude's choices;
  the participant's decisions are logged above by the main thread). CPU only; the draws, the checker, the
  recordings, the training and the policy runs are on the Mac; no GPU job and no model call.
  - **Layout sampler** (`scenespec/policy/layout.py`, not part of the judged eval). It takes a verified scene and
    keeps the object, its size and the target (kind, footprint, half-width, height) as written. It redraws the
    object and target positions uniformly over the spec's x and y bounds and the yaw (0 for half the draws, uniform
    over the spec's range for the other half), the same rules as the first neutral test, redrawing positions up to
    50 times until the checker's start gap holds. One random stream per scene id, seed 20261211; up to 5 draws a
    scene, the first that passes is kept. Check: the scale-run scenes and the yield piles were verified with no
    size reference (stage 1, the stage 2 checks that need no size reference, stage 3), so a resampled scene must
    pass that same check.
  - **Training piles.** The sampler is applied to the policy test's 4,583 training scenes; the scripted arm is
    recorded again in each kept scene and only recordings where it succeeds are used. Subsets of 50, 200 and 1,000
    are the first recorded scenes in the same hash order as before, nested; "all" is every recorded scene. Two
    seeds each (0 and 1). The same network, state, action, idle-frame rule and settings as the policy test, unless
    a change is logged first; any such change is decided on validation scenes only: 100 resampled training scenes
    outside the 1,000 subset.
  - **Equal layouts for the three writers.** The same sampler on the three piles of the yield comparison (1,091,
    1,563 and 1,773 usable scenes), the arm recorded again, one policy a pile, seed 0.
  - **First neutral test: the working test.** Every policy of this block is scored on it as the work goes, next
    to the old numbers.
  - **Correction rounds, only if the all scenes policy (mean of two seeds) is under 70 percent on the first
    neutral test.** A round: each all scenes policy runs closed loop in 1,000 resampled training scenes (the next
    1,000 in hash order each round, wrapping); at every visited state the scripted controller's command is the
    label: the command its own recording of that scene gives at the recorded frame nearest to the visited state
    (fingertip position, gripper opening and object position; idle frames left out; the search moves forward only,
    within 20 frames of the last match). The new pairs are added to that seed's training pairs and the policy is
    retrained from scratch with the same settings. **Stopping rule: stop when the mean of the two seeds reaches 70
    percent on the first neutral test, or after 5 rounds, or when 3 hours of wall clock have passed since the first
    round began, whichever comes first.** Round count and scores per round are reported.
  - **Final policies:** the two all scenes policies after the last correction round (or as first trained, if no
    round is run), and the three equal-layout pile policies as trained.
  - **Second neutral test, scored once at the end.** 500 scenes built as the first (the same rules and checker),
    seed 20261210, with object names that are in no scale-run sentence and were not drawn for the first neutral
    test (none of its 660 draws). It is built now and nothing is run on it until the final policies exist; then the
    scripted controller (the ceiling) and the final policies are run on it once.
  - **Sameness table.** From saved answers only: the share of parsable scenes whose object position is the writer's
    most common object position, the same for the target position, and the share with yaw 0.
- 2026-12-07, evening. Participant, again: **the limits for OpenAI and grok (xAI) are unlimited.** The caps of 12 and
  18 dollars in the evening block no longer apply; estimates are still given before each paid call. The two runs on
  the 1,000 items of seed 20261208 were started with stop lines near 10.7 and 17.0 dollars; if one stops short it
  is finished from its cache.
- 2026-12-07, evening. Participant's block "A library of real objects from NVIDIA's set, and a video". Looks only;
  the entry, the judged eval command and every score stay unchanged; it runs alongside the evening block.
  - Nothing from the NVIDIA set (nvidia/USDCraft-10K, arXiv 2610.11322) is stored on the Mac: downloading,
    converting and rendering run on Modal; the files live on a Modal volume and in a new private Hugging Face
    dataset repo with a neutral name, with the Apache 2.0 text and a notice naming the source. The Mac holds only
    code, the small index and finished pictures and videos.
  - Library: handheld and tabletop objects, visual shape converted to a mesh MuJoCo can draw with its colours (a
    jointed object as one fixed shape in its rest pose, heavy meshes reduced); a search index (id, category, title,
    prompt text, size, mass, mesh path); a lookup from an object phrase (category and title words first, then the
    prompt text; among variants the one whose proportions are closest to the predicted box; nothing when there is no
    close match). Use: looks only, the box does the physics; library shape first, then the current meshes, then the
    box. A contact sheet of 24 scenes, old beside new. The private demo re-rendered, live requests fetching shapes
    from the Hugging Face repo with a cache on the Modal volume, the page naming the source. The NVIDIA set joins
    builds_on as used for pictures only.
  - Video: 60 to 90 seconds plus a cut of about 20 seconds, rendered on Modal, 1080p at 30 frames a second. Every
    scene shown is a real output of the model named on screen; a caption where the layout sampler shuffled
    positions; on-screen text only task sentences, model names, check names and numbers; no claim about training a
    robot policy; no music. End card numbers only from the manifest and the writeup folder.
  - Money: Modal up to 4 dollars (CPU or the cheapest small GPU); the floor of 17 dollars stays; no other paid call.
  - Claude's reading: the 4 dollars and the 3 dollars of the layout block cannot both be spent in full with the
    floor at 17 and the balance at about 21.4; the floor wins. The library gets up to 1.5 dollars, the video up to
    2.5, and each job is launched only if the balance after it stays above 17. The licence of the NVIDIA set is
    checked on its dataset card before anything is copied; if it is not Apache 2.0 the work stops there.
- 2026-12-07, evening, before any match of the shape library is judged (the library fork's choices; looks only):
  - Source checked through the Hugging Face API before anything was copied: `nvidia/USDCraft-10K` is public, not
    gated, licence apache-2.0, tagged arXiv 2610.11322; 10,000 objects in its manifest; each object's `meta.json`
    carries the size class.
  - Kept: size class handheld or tabletop (furniture and large are left out). Converted on Modal: the visual
    meshes of the flattened stage in world coordinates at the rest pose (a jointed object is one fixed shape),
    collision shapes left out, triangles coloured by the bound material's constant diffuse colour or displayColor
    (textures are not baked: a textured part takes its constant colour or a neutral grey), up to 6 colour groups
    (a group under 1 percent of the surface joins the nearest in colour), reduced only above 30,000 triangles.
    One compressed .npz per object, on the Modal volume folder `library/` and in the private dataset repo
    `Chidera123/shapes-private` with the Apache 2.0 text and a notice of the source and of the changes.
  - Lookup (`scenespec/library/shapes.py`): colour, size and material words of the phrase are dropped; match levels:
    5 the phrase is the category, 4 the category has the same head word and holds the phrase's words (the category
    with the fewest extra words), 3 a title with the same head word, 2 the first clause of the description ends
    with the phrase. Among the variants of the best level, the one that needs the least stretch to fill the
    predicted box; the shape stays upright unless a turn needs 1.25 times less stretch. **No close match:** no level
    matches, or every match needs more than 2.0 times stretch (the limit of the earlier meshes). Then the earlier
    mesh table is tried, then the box. A named colour replaces the shape's main colour when it is further than 0.35
    from it.
- 2026-12-07, evening, before the full draft of the video is rendered (the video fork's choices; code
  `scenespec/video/`, scenes in `scenespec/video/shots_v0.json`). Every scene is a saved answer; no layout is
  shuffled (the layout sampler is not used in the video).
  - Shot 1 (three tasks): dev tasks in id order where the entry's answer (the adapter with the donor vote,
    `m_m1_dev.json`) passes stages 1 to 3 and the scripted arm succeeds, different object names; the first three,
    not all with the same relation; a candidate with a real shape on file goes first. Shown as "Gemma 4 26B + our
    adapter".
  - Shot 2 (base beside ours): dev tasks in id order where base Gemma's saved answer (`hf/o_base.json`, the run
    that scores 75 of 257) is readable and compiles and fails a stage 2 or 3 check while the entry's answer passes
    with the arm succeeding; the first such task, then the next whose first failed check has another name:
    `dev2_v0_avocado_02` (target_size_plausible) and `dev2_v0_crayon_01` (object_fits_target). The arm runs in
    both scenes; the check name is shown over base Gemma's side.
  - Shot 3: the first clutter item with 4 objects of the second multi-object test whose answer by the adapter
    passes stages 1 to 4: `multi_20261212_0019`.
  - Shot 4: the first 24 verified scale-run scenes that pass stage 4, different object names, playing at once, then
    the montage of scale-run pictures; named on screen as the earlier adapter (v11), which wrote those 6,000.
  - Shot 5: the demo's first four real next to sim pairs whose scene is a scale-run scene; left a frame of the
    public lerobot/droid_100 sample, labelled "DROID episode N".
  - Shot 6: numbers only: dev 220 of 257 (base Gemma 75); held-out object names 168 of 210 (59); multi-object 155 of
    300 (base Gemma with examples 14); 6,000 scenes, 97 percent pass, about 0.24 cents each.
  - Render: MuJoCo's own renderer with EGL on one T4 per clip, 1920 x 1080, 30 frames a second, shadows and
    reflections on, 4x multisampling, a procedural plank texture made in code, one key light with shadows and one
    fill light, the Menagerie Panda's visual meshes; the arm's motion is the scripted controller's, played faster
    than real time (a 14.6 s attempt in about 5 s). H.264, yuv420p.
- 2026-12-07, evening. The three helper agents stopped on a usage limit (resets December 13); Claude (now Opus 5.5)
  carries their work on. Policy retest: the all scenes policy with resampled layouts scored 57.0 and 61.8 on the
  first neutral test (mean 59.4, under 70), so the correction rounds apply. The first correction run stopped with
  the agent during round 1 (its round 1 weights were trained but never scored). **The correction rounds restart
  from round 0 with the logged procedure unchanged; the 3 hour time box counts from this restart.** Lost round 1
  weights are not used.
- 2026-12-07, outcome. sol and grok with the few-shot prompt (fewshot_v1) on the 1,000 generated items of seed
  20261208, the set the entry was gated on, scored with the eval command's --answers path (stages 1 to 3): sol
  677 (seen 411, unseen 266), 9.71 dollars; grok 567 (seen 346, unseen 221; see the correction below). On the same items: the entry 690
  (seen 452, unseen 238), base Gemma 156 (110, 46). sol passes more unseen-name items than the entry (266 against
  238).
- 2026-12-07, correction. **My mistake: two grok runs wrote to one cache at once.** The interrupted first run was
  still alive when I finished grok from its cache, so 314 of the 1,000 tasks were asked twice (16.77 dollars in
  all, about 4.09 of them duplicate calls) and the two runs kept different copies (565 and 578 passed). Rule used:
  the first answer asked for each task counts. With it grok passes 567 (seen 346, unseen 221); 12.68 dollars for
  the counted answers. sol was not affected (1,000 rows, one per task, 677).
- 2026-12-07, outcome. **Policy retest (descriptive, no rule).** Layout sampler applied to the scale-run scenes;
  policies on resampled layouts, first neutral test (mean of two seeds): 50 scenes 2.2, 200 scenes 30.0, 1,000
  scenes 51.2, all 4,517 scenes 59.4 (before the layout fix 6.8 and 4.6); scripted ceiling 86.4. Equal layouts for
  the three writers (one policy each): base Gemma plain 52.0, base few-shot 54.4, our model 55.8. The all scenes
  policy was under 70, so correction rounds ran: 5 rounds (the round limit), first neutral test mean by round 59.4,
  57.9, 60.0, 63.2, 60.5, 63.6. (The round-2 crash of the first attempt was a naming bug in the correction step,
  fixed; the rounds then reran from round 0 and reproduced round 1 exactly.) **Second neutral test, scored once at
  the end, the number to quote:** all scenes policy after the corrections 62.0 and 57.8 (mean 59.9); equal-layout
  policies: base Gemma plain 53.4, base few-shot 56.4, our model 54.4; scripted controller 87.6
  (`scenespec/results/policy_retest_v0.json`). Reading: with layouts equalised, the scene writer makes little
  difference to the policy (53 to 56 percent), and our model's scenes give no advantage.
- 2026-12-07, outcome. **Shape library.** nvidia/USDCraft-10K (public, Apache 2.0, arXiv:2610.11322): 10,000 objects
  in the manifest; 5,280 handheld or tabletop converted on Modal, 0 failed, 1,188 reduced, 528 categories; private
  repo `Chidera123/shapes-private`, 5,285 files, 623 MB, with the licence and a notice; index
  `scenespec/library/index_v0.json` (3.9 MB). The first full conversion hit the Hub's request limit and stopped
  with the agent; it resumed from its per-object records. Lookup fixed on review of the contact sheet (Claude's
  choices): no match on the description alone (it gave a chainsaw for "battery", a peeler for "carrot", an eraser
  for "marker", a desk phone for "microphone"); title matches only for titles of five words or fewer; "tin" no
  longer read as "can"; categories rejected for one head word: knife block, concrete masonry block (block), towel
  bar, crowbar (bar), tape measure (tape), watering can (can), trophy cup (cup), binoculars (glass, glasses),
  kitchen timer (magnet), welding torch (torch). Name coverage after the fixes (library shape / library or the
  earlier mesh table): dev names 21 / 38 of 48; training names 49 / 54 of 146; scale-run names 179 / 191 of 2,229.
  Contact sheet: `scenespec/media/library_v0/contact_sheet.jpg` (24 scenes, old beside new). Left as is: an egg
  drawn as a blue egg variant (an odd colour among the egg variants, not a wrong object).
- 2026-12-07, outcome. Private demo: gallery (32 scenes) and the six stored examples re-rendered on Modal CPU with
  library shapes; live requests fetch shapes from the private repo and cache them on the volume
  (`/mnt/halo/shape_cache`); the page names the source. One live request checked ("put the hammer in the box"):
  library shape (claw hammer), adapter hash 7c2400fb806e, every check passes. A first request from a cold start took
  over 150 s and got Modal's redirect; resending the same sentence returned the stored answer. builds_on gains the
  NVIDIA set, pictures only.
- 2026-12-07, outcome. **Video.** Test render of shot 1 (15 s, current meshes) and the full draft rendered on Modal
  T4s. Delivery `entry_video_v2`: 78.5 s, 1080p, 30 frames a second; short cut 22.5 s; three GIFs (2.4 to 3.2 MB);
  a frame sheet with one still every two seconds; a shot list with the task id and model of every scene
  (`scenespec/results/video_v0.json`). The full video is in the private dataset repo (video_v0/), the small files in
  `scenespec/media/video_v0/`. Fixes on review of frame sheets: the end card's notes ran off the frame (moved under
  the numbers); library shapes were looked up by the bare noun, which drew a cookie cutter as a pipe cutter (now by
  the sentence's phrase, as the demo does). Shot 1 under the logged rule: the eraser (library shape), the avocado
  (earlier mesh), the lighter (box). No layout shuffled, no music, no policy claim.
- 2026-12-07, money for the evening blocks. Modal: about 2.6 dollars since the evening block began (billing summary
  208.59 to about 211.3; the library conversion, publish, sheets, demo re-render and one live request, the test
  render and three full renders), balance about 18.7 (floor 17). OpenAI 9.71 (sol, 1,000 items). xAI 16.77 (grok,
  1,000 items, 4.09 of it duplicate calls by my mistake). Hugging Face 0 in these blocks.
- 2026-12-07, night. Participant's block "Demo fix, video fix, submission dry run". The entry, the judged eval
  command and every score stay unchanged; no training, no scoring, no sealed sets; no helper agents; Modal up to 1
  dollar in total, floor 17; no other paid calls. Demo: live requests answer at once with a job id, the work runs as
  a spawned Modal job, the page polls it and shows a plain status line with elapsed seconds; on failure or after 5
  minutes it says so and offers the stored example for the closest sentence, labelled as stored. Video v3: shot 1 =
  the first three dev tasks in task id order that pass all four checks with the entry model and have a library
  shape (the rule written in the shot list), camera closer in shot 1; v2 kept as the alternate; v1 deleted from the
  private dataset repo. Writeup folder: the sameness, retest and API tables as reported, with seeds and item
  counts, and one plain sentence each in the policy and API notes; the earlier policy claim marked withdrawn.
  Submission dry run, check only.
- 2026-12-07, night, outcome. Demo: live requests run as spawned jobs (cold: first reply 4.5 s, answer at 127.8 s;
  warm: first reply 0.6 s, answer at 27.0 s; no reply long enough to meet Modal's redirect). Video v3: shot 1 =
  dev_v0_0004, dev_v0_0005, dev_v0_0010 (all "fork", library shape), close camera; only shot 1 re-rendered; v2 kept;
  v1 deleted from the private dataset repo. Writeup folder: the policy fact sentence, the earlier claim marked
  withdrawn, the neutral test seeds, the unseen-names sentence. Dry run: findings and checklist in NOTES.md.
  Modal for the block about 0.3 dollars (billing summary 211.00 to 211.08 so far; it lags), balance about 18.9.
- 2026-12-07, night, part 2. Participant's block "Video v4 that shows the improvement, in color" (saved outputs
  only, no helper agents, Modal up to 1.50 dollars, floor 17). Outcome: v4 rendered, 82.5 s
  (`scenespec/results/video_v4.json`). Selection by the stated rules in the dev set's own order (dev, then dev2),
  written in `scenespec/video/shots_v4.json` and the shot list: shot 1 dev_v0_0004 (fork, library shape); shot 2
  wrong size dev_v0_0075, no scene (the answer fails stage 1: unknown_value) dev_v0_0063, target too small
  (object_fits_target) dev_v0_0005; **"object off the table or falling" was not found**: no base dev answer fails
  first at stage 3, since stage 2 catches those answers before the physics runs; shot 3 dev_v0_0004, 0016, 0017,
  0047, 0082, 0088, 0120, 0124, 0132, 0143, 0154, 0168 (12 library categories, all from dev); the wall every task of
  dev (75 and 220), held-out set A (59 and 168) and the second multi-object test (14 and 155). Base Gemma's saved set
  A answers had no per-task verdicts on file; they were scored once with the eval command's --answers path (59, as
  before; no new model answers). Fix on review of the preview: library shapes were off in v4's own module (now on)
  and the answer panel sat under the badge row (moved down). Modal for the block about 0.82 dollars by the billing
  summary (211.08 to 211.90), balance about 18.1.
- 2026-12-07, night, part 3. Participant's block "Video v5 polish". Outcome: v5, 79.5 s, next to v4 (kept) in the
  private dataset repo (`scenespec/results/video_v5.json`). Shot 5 by the new rule: multi_20261212_0260, the first
  item of the second multi-object test in id order that passes all checks with the entry and where every object
  finds a library shape (2 of 2: stepper motor as an electric motor, camera lens as a digital camera). In the video's
  own simulation the arm lifts, carries and releases both objects onto the pan but goal_reached comes out false; the
  scored run of the same answer passes every arm check; kept as the rule chose it and noted. Camera in shots 1 and 3:
  close to the held object during the pick, at a distance set from its longest side (about a quarter of the frame
  height; the 18 cm fork already fills that at the wide distance), then easing back. End card 3 s. Only the changed
  clips were re-rendered. Modal about 0.12 dollars.
- 2026-12-07, night, part 4. Participant's block "Final video fix". Shot 5 rule tightened: the run recorded for the
  video must pass every arm check including goal reached, and a library match counts only when it is the same kind
  of object as the name (match level 4 or 5: the category is the name or has its head noun); unmatched objects are
  drawn as boxes. No passing item of the second multi-object test has every object matched, so the first with the
  most (2 of 3) was taken: multi_20261212_0017 (cherry tomato as Tomato, safety padlock as Industrial Padlock, ten
  rod a box); its recorded run passes every arm check. Only shot 5 re-rendered; v6 is the delivery video; v5 kept.
  Modal about 0.06 dollars.
- 2026-12-07, night, part 5. Participant's block "Video v7: a story that shows why fine-tuning is needed". No training,
  no scoring, no sealed sets. Selection from saved dev answers only (scenespec/video/select_v7.py, shots_v7.json):
  base = scenespec/results/hf/o_base.json, entry = m_m1_dev.json donor_vote_outputs; "the entry passes" = stages 1 to 3.
  Size error ratio = distance from the nearest edge of the real range (object extents sorted, target half width and
  height), as a ratio; 88 dev tasks qualify; top 5 with distinct object names. Size chart: longest side against the
  real range of the longest side; "in band" = every extent in range with no tolerance. My own decisions: (1) the
  opening clip follows the rule (largest ratio, buildable): dev2_v0_lighter_00; the base arm still places it, so the
  hook shows the size check failing, not the arm; (2) before and after views use one fixed camera distance (not the
  close camera, which hides size) and faint boxes for the real size range on object-size errors; (3) real next to sim:
  no same-kind duck; no later DROID pair has a same-kind match, so only episode 60 (green block) is kept; (4) shot 6
  runs 16.4 s, not about 10, because the arm at real speed takes 12.3 s; (5) the voiceover gaps are the title card,
  the failure bar, the size chart, the definition card and the end card. v6 kept; v7 is the delivery.
- 2026-12-07, night, part 6. Participant's block "Video v8: rebuild the story around fit failures". No training, no
  scoring, no sealed sets. Selection scenespec/video/select_v8.py -> shots_v8.json, saved dev answers only. Fit ratio =
  the object's footprint over the target's opening as the checker measures them (footprint at the object's yaw, the
  diagonal in a round container, against twice half_m; on a surface the narrow side). "Arm visibly fails" = the
  scripted arm fails at least one of its checks on base's scene. My own decisions: (1) objects stage 4 gives no
  verdict on (pen, pencil, straw, chopstick) are skipped, since the simulated gripper cannot hold them at all, so their
  arm failure says nothing about fit (this removed dev_v0_0077, chopstick, ratio 2.25); (2) the ranking pool is the 72
  fit-first failures the entry fixes, not all 90 (dev_v0_0036 ties the top ratio but the entry fails it), so the label
  reads "4 worst fits of 90 (ranked among the 72 the entry fixes)"; (3) the fix line shows both numbers, footprint and
  opening, because in 4 of the 5 the entry stands the object upright rather than widening the cup; (4) the
  already-in-goal line shows the checker's start gap. v7 kept; v8 is the delivery.
- 2026-12-07, night, part 6, after the first v8 render. dev_v0_0154 (spatula) fails the scripted arm locally but its
  recorded run on Modal passes (a borderline physics result that differs between machines). Rule applied: the 4 worst
  fits are the first 4 of the ranked candidates whose run recorded for the video fails; the problem clip chooses them
  and the fix clip refuses to render if a base run passes there. The spatula is replaced by dev2_v0_toothpaste_02
  (ratio 1.93).
- 2026-12-07, night, part 7. Participant's block "Video v9: two small fixes to v8". The footprint plate and its
  caption removed (v8 used no size-range boxes); failed checks shown in the failure bar's plain words, including
  "not a valid output" for the broken output and "object already in the goal" in place of v8's "object starts in the
  goal". Only h1, pr3, f5, of8 and loop re-rendered (scenespec.video.v8 --version 9); the rest reused. v8 kept; v9 is
  the delivery.
- 2026-12-07, night, part 8. Participant: "we dont want a voiceover you should just add that to the video then". The
  on-screen text rules are widened for v10 to explanation: an explainer card of what the model does (sentence ->
  Gemma writes the scene -> simulator builds it -> scripted arm tries it; the four checks; how it was fine-tuned) and
  short section cards. Voiceover gaps and the captions file dropped. Labels per scene cut to: before/after label,
  model, failed check in plain words, the four badges, one number line, how picked and the checker note (top right,
  two short rows), disclosure. Failure scenes 4 s each. The one take moved after the explainer. Shot 9 re-rendered
  with the same labels (the first 6 colour reel scenes whose recorded run passes all four checks, and the
  multi-object scene). v9 kept; v10 is the delivery.
- 2026-12-07, night, part 9. Participant's block "Video v11: shapes that make sense". Rules applied in every shot:
  a library shape is drawn only in its resting pose (the shape's up axis stays up; scenespec/library/shapes.py
  stretch(upright_only)) and within the usual stretch limit, else the plain box with no caption; one variant per
  object on both sides of a before/after shot (and both sides of the walls), chosen from the entry's box; when either
  side cannot show it in its resting pose, both sides get the plain box. My own decisions: (1) only same-kind library
  matches (match level 4 or 5) in every shot, as in v6 shot 5; (2) the older repo mesh table is no longer used as a
  fallback (it can turn meshes and carries no caption): every other object is a plain box; (3) all wall tiles
  re-rendered under these rules (63 tiles had a turned shape and 20 a loose match under the old rules); (4) the 6,000
  montage (a v0 picture with standing pens, pencils and a spatula) replaced by the same 24 scale-run scenes redrawn
  under these rules. New fit rule: shots_v11.json via select_v8 --lying (entry's object height its smallest extent;
  entry's opening wider than base's); 32 of the 72 qualify.
- 2026-12-08, v11 frame check. The colour reel's toothbrush (dev_v0_0047) was an electric toothbrush shape standing on
  its end (its own resting pose is upright, so the pose rule let it through); for v11 the reel takes only objects
  lying down (height the smallest extent) that get a library shape: the toothbrush scene is replaced by the egg
  (dev_v0_0124). Library colours left as they are (the orange block shows dark green, the egg teal).

## 2026-12-08. Freeze: the entry is final

- Participant's decision: the current entry is final. No more training, data or model changes in this repo. Video v11
  is the final video. Sumanth's work is a separate second submission and does not touch this repo, its HF repos or
  its manifest.
- Tag `freeze-v1` = commit 45b0786b (branch work, "Video v11, the delivery ..."). Commits after the tag add logs and
  writeup material only, no code, data or model change.
- Adapter: https://huggingface.co/Chidera123/gemma4-26b-a4b-lora-main, revision
  3e13a23cd486dfa166b027abea09bf99e9f3dade (the adapter at the repo root; adapter_model.safetensors sha256
  7c2400fb806e39219d8737dbd8d77cdfd4e0d46de5e2c9f474d128fb8185ff29). The v12, v11 and v3u folders in that repo are kept
  and not used.
- Training file: scenespec/multi/data/sft_multi_v1.jsonl (26,679 rows; training set v12 plus 6,000 multi-object
  rows), in dataset repo Chidera123/gemma4-lora-main-files (revision c729eb13d63f35c14520f5ab7661977422cde87a), sha256
  59f5e51e74e17d1c499dd063e97646204c0b3be82b9e57352a41852fd112f386. Training command: python -m scenespec.train_plain
  --data scenespec/multi/data/sft_multi_v1.jsonl --tools_field tools --name run-m1 --out_dir /tmp/ckpt --report
  /tmp/ckpt/run-m1_train.json --epochs 2 --seed 0 (recipe scenespec/configs/gemma4-26b-a4b-sft-lora.yaml).
- Eval command (judged): python -m scenespec.eval --data scenespec/data/test_v0.jsonl --sizes
  scenespec/data/sizes_v3_test_reviewed.json --frozen_test_ok --seed 0 --bootstrap_mujoco --adapter
  Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote. The last line printed is the judged score. Not run
  on the sealed test set yet; the one test run waits for the participant's go.
- Delivery video: v11, HF dataset Chidera123/gemma4-lora-main-files video_v0/entry_video_v11.mp4 (short cut
  video_v0/entry_video_v11_short.mp4); loop, GIFs and frame sheet in scenespec/media/video_v11/.

## 2026-12-08. The one test run (participant's go: block "Test run and cards")

- Written before the run starts. One job `t1` on one Modal H200 (`gpu-job`, JOB_ONLINE=1, JOB_EXTRA = test_v0.jsonl and
  sizes_v3_test_reviewed.json): the judged eval command exactly as frozen, seed 0, first with the adapter, then the
  same command without `--adapter` (base Gemma). `--out` is added to save raw outputs; it does not change scoring.
  No set B, no fresh set, no few-shot row.
- Rule for the manifest: `result.baseline` = base Gemma's printed percent, `result.value` = the last line printed by
  the adapter run (donor vote), `result.repeats` = 1 (the participant asked for one seed; the template asks for 3, so
  this is stated in the notes). Points added for the test set: alone, self-splice, donor vote. Whatever the numbers
  are, they are reported and not rerun.
- Money: Modal floor 13 for this block only, cap 3 dollars. Balance before: 15.96 (credits used 214.04 of 230).
  Estimate about 1,600 s, about 2.20 dollars; job timeout 2,100 s so the worst case is about 2.95 and the balance
  stays at or above 13.
- 2026-12-08, outcome of the test run (job t1, 1,256.5 s, about 2.01 dollars; credits used 214.04 to 216.05, balance
  about 13.95, above this block's floor of 13). Test set, 300 tasks, 229 scored, 71 unsupported: base Gemma 79
  (34.5%), adapter alone 177 (77.3%), self-splice 184 (80.3%), entry (donor vote, last line) 194 (84.7%). Against dev:
  the entry 84.7 against 85.6 (0.9 points lower), base 34.5 against 29.2. Manifest: result.baseline 34.5, value 84.7,
  repeats 1; four test points added. Not rerun. Cards: adapter card license apache-2.0 with a "Training data terms"
  section; dataset card license other, with every source, its license and a link. Both stay drafts in competition/;
  nothing published, every repo private.

## 2026-12-08. Demo v2: anyone can use it, before vs after

- Participant's block "Demo v2". The entry, the eval command and every score stay unchanged; no training; no helper
  agents; push only to origin, branch work; the Space stays private until submission day. Money: Modal up to 1.50
  dollars for building, floor 12; worst-case live spend from now to December 18 at most 5 dollars.
- Balance before: about 14.06 (billing summary: credits used 215.94).
- Estimate before any spend: CPU renders of 9 examples (both sides, with clips), 24 gallery scenes and 1 pair, about
  0.25 dollars; measuring a cold and a warm live request on the A100 80 GB, about 0.25; the 3 live test sentences,
  about 0.30; total about 0.80, cap 1.50.
- Claude's choices, written before anything is drawn or measured:
  - Token: the Space becomes a Docker Space with a small backend (`scenespec/demo/space/app.py`) that serves the
    page and forwards to the Modal endpoint. The endpoint URL and the token are Space secrets; the page calls only
    the Space's own `/api/*`. The Modal front still refuses any request without the token, so the endpoint cannot be
    used directly even if its URL leaks. The backend throttles live requests (4 a minute in all, 2 per visitor) and
    caches the limits for 60 s, so a flood cannot keep the endpoint's CPU front awake.
  - Caps are enforced on Modal (authoritative): a daily cap (UTC) and a total cap since demo v2; a repeated sentence
    is answered from the store and counts for neither. Each GPU call is stopped after 240 s; the GPU idle window is
    30 s; the CPU front shrinks to 0.125 CPU, 256 MB, one container, 2 s idle. The cap values are set after the cold
    and warm measurement so that the worst case (every request cold, each hitting the 240 s limit) plus the CPU
    front stays at most 5 dollars.
  - Live requests run base Gemma with the plain prompt and the adapter off, and the entry (adapter with the donor
    vote), in one GPU job. Each side shows video v11's four checks (valid output, sizes in range, scene settles, arm
    places it) and every failed check in plain words in red. Sizes for a live sentence come from the size table, as
    in the eval command's hand-written path (`make_items.one_sentence`); no range on file shows "no verdict".
  - Stored examples (rules in `scenespec/demo/stored_v2.py`): dev_v0_0005 (fork into the red bowl), the 4 fit
    failures of video v11, its already-in-goal task (plush toy), its broken output (lemon), then the first 2 dev
    tasks in task id order where both pass checker stages 1 to 3: 9 in all. Stages 1 to 3 are the saved verdicts;
    the arm runs on CPU.
  - Shapes (video v11 rule, `shapes.resting_row`): one library variant per object, chosen from the entry's box, only
    of the same kind (match level 4 or 5) and only if it fills every side's box in its resting pose; otherwise the
    plain box on both sides (no mesh table, no rounded stand-in shape).
  - Gallery: the 6,000-scene run, verified scenes where the arm also does the task, in id order, one per object name,
    object lying in its resting pose with a same-kind resting variant; the first 24. Real next to sim: video v11's
    pairs (only episode 60, the green block).
  - The Space `Chidera123/demo-private` is moved to `Chidera123/demo` so that the word "private" is not in its
    address; it stays private.
- 2026-12-08, outcome (`scenespec/results/demo_v2.json`).
  - **Token, changed from the plan:** Hugging Face gives this free account no quota for a Docker Space (403
    "cpu-basic quota limit" with its only Space paused), so a backend in the Space would need a paid plan. Claude's
    choice instead: the Space stays static and there is no token at all. The page calls the Modal endpoint, which
    accepts no token; the caps enforced on Modal are what bound the money. Also on the front: 4 live-request attempts
    a minute in all, and CORS limited to the Space's own address (`chidera123-demo.static.hf.space`). Secrets of the
    Docker attempt removed from the Space. The Modal secret `web-token` and `DEMO_TOKEN` in .env are no longer used
    (left in place).
  - **Limits chosen:** 3 live requests a day (UTC), 7 in all since demo v2; GPU startup stopped at 300 s, a run at
    180 s, idle window 30 s. Worst case to December 18: 7 requests x (300 + 180 + 30 s) x 0.00081 dollars a GPU second
    (all in, from the billing summary) = 2.89, plus the CPU front kept awake for the whole 10.3 days = 1.95; total
    4.84, under 5. Counters were reset after the tests, so visitors start at 3 and 7.
  - **Cost per live request** (both models in one job): warm 34 to 55 s, about 0.06 dollars with the idle window;
    cold 220 s in the browser test, about 0.20. The first cold start on a newly deployed image took about 4 minutes
    before the model loaded and did not answer within 300 s (measurement only; the limits above were set after it).
  - **Tests in the browser:** stapler (cold) 220 s, apple 39 s, banana 34 s; both sides shown with the four checks
    and failed checks in red; the limits counted down 3/7 -> 2/6 -> 1/5 -> 0/4; a fourth sentence was refused on CPU
    with the plain daily-limit message and the closest stored example, labelled as stored. Network: the page's only
    other host is the Modal endpoint (`GET /status` with no query and no auth header); no token in the page source.
  - Stored examples: 9; base fails as video v11 shows (fit x5, already in goal, not valid), entry passes all four;
    both-pass examples dev_v0_0001 (pineapple plush toy) and dev_v0_0002 (purple toy). Gallery 24, all library shapes
    in resting pose. Fix on review: a scene that builds but does not settle (the plush toy's base answer) is now drawn;
    "the arm's run is shown" only where a clip exists.
  - Screenshots: `scenespec/media/demo_v2/demo_v2_desktop_full.png` (1280 wide) and `demo_v2_phone_full.png` (390
    wide), from the published files served locally with headless Chrome (CORS checks off so the live limits load);
    the published `index.html` is byte-identical to the local copy. The extension cannot take full-page captures.
  - Money: credits used 215.94 -> 216.53, about 0.59 dollars (the summary lags); balance about 13.47, floor 12.

## 2026-12-09. Demo v2 fixes (block "Demo v2 fixes", December 8 night)

Entry, eval command and scores unchanged; demo only. Written before the deploy and the live test.

- **Badge 2 is "sizes and fit".** It is red when any stage 2 check fails: object or target wrong size, object doesn't
  fit the target, object already in the goal, wrong kind of target, too wide for the gripper. One function
  (`badges_of` in `scenespec/demo/pipeline.py`) makes the four badges and, for each badge, the failed checks in plain
  words, so a badge is red exactly when it has failure text. The page writes the failure text grouped by badge.
  Stored examples are re-judged from their saved checks (`rejudge`) when the Space is built; the live answers already
  kept on Modal (3 sentences) are re-judged the same way in place. No re-render, no money.
- **The "empty" banana result.** Finding: the live job for "pick up the banana and put it in the bowl" returned a
  full answer on both sides (kept on Modal: base fails fit and the arm, the entry passes all four), and the page shows
  it. The empty cells were in Claude's report of the test, not in the page: the page was not looked at after that
  run. Guard added anyway: a job whose reply has no answer on either side is reported as "the model gave no answer
  this time", is not stored, and the page shows that sentence with the closest stored example, labelled as stored. A
  side whose model output is empty shows "The model gave no answer this time." in its column, never an empty column.
- **Limits:** 3 live requests a day (UTC), total raised from 7 to 15 (participant's number). Worst case to December
  18: 15 x (300 + 180 + 30 s) x 0.00081 = 6.20 dollars of GPU, plus the CPU front kept awake 1.95; total 8.15. This
  is above the earlier 5 dollar bound, and against a balance of about 13.53 it could take the balance to about 5.4,
  below the 12 floor. Flagged to the participant; the number is theirs.
- **Live test:** one warm sentence. A warm GPU needs one request just before, so two live requests are sent (one to
  start the GPU, then the test sentence within the 30 s idle window). Estimate about 0.25 dollars; cap 0.50. Counters
  reset afterwards.
- 2026-12-09, outcome. Deployed (total cap 15) and the Space rebuilt (still private). Page checks: on all 9 stored
  examples the red badges equal the badges named in the failure text; a faked empty reply shows "The model gave no
  answer this time." and the closest stored example; a faked one-sided empty reply shows that sentence in its column.
  Live: "put the marker in the cup" 115 s (cold, to start the GPU), then "put the mug on the plate" 62 s warm; both
  sides shown, base red on "sizes and fit" with matching text, entry passes all four; limits counted 3/15 -> 2/14 ->
  1/13; counters reset to 0 afterwards. Credits used 216.47 -> 216.67 (about 0.20, lags); balance about 13.33.

## 2026-12-09. Final model card and dataset card (block "Final model card and dataset card")

No training, no scoring, no paid calls. Both Hugging Face repos stay private.

- Files: `competition/MODEL_CARD_DRAFT.md` and `competition/DATASET_CARD_DRAFT.md` renamed to `MODEL_CARD.md` and
  `DATASET_CARD.md` and rewritten; each uploaded as README.md (model repo commit 4d5b3c1b, dataset repo commit
  9231d4bc). The adapter weights are unchanged; only README.md was added.
- `base_model: google/gemma-4-26B-A4B-it`, the `MODEL` of `scenespec/eval.py` (revision 4d7ae498, named in the
  card's code). Added `base_model_relation: adapter`.
- Score numbers from `competition/writeup_material/FACTS.md`. Numbers not on the sheet come from the repo files
  named next to them: row counts (counted from the files, which match the Hub copies byte for byte), the size table
  and held-out counts (`size_table_v1.json`, `names_v12_split.json`, `sft_v12_summary.json`), the contamination
  result (`scenespec/results/contamination_v2.json`, against `sft_multi_v1.jsonl`: 0 exact matches in every set).
- How to use: the example is dev task `dev_v0_0084` "put the blue pen in the bowl" (an unseen object and target
  pair), the adapter's saved greedy answer from `scenespec/results/modal/m_m1_dev.json`. Chosen because the adapter
  alone passes it and its answer is also the judged (donor vote) answer, so the snippet (plain adapter, eval prompt
  via `build_prompt`) gives exactly that output. The build-and-check line was run locally on CPU: stages 1 to 3 pass.
- Frontier table: the multi-object column's base Gemma entry is its few-shot row (14), the only base row of that
  test. No API dollars are on the facts sheet for the multi-object rows, so none are shown.
- Model repo folder `aux` (the second adapter of `--vote`) is now described; the draft did not mention it.
- Dataset card: `size_categories` corrected to 10K<n<100K (26,679 rows). Configs `sft_multi_v1` (default),
  `sft_v12`, `scenes_6000`. Mesh, video frame and shape sources added to the license table (YCB, Google Scanned
  Objects, Objaverse per NOTICE.txt; lerobot/droid_100; nvidia/USDCraft-10K). `MUJOCO_LOG.TXT` in the dataset repo is
  a stray log; listed as such, not deleted.
- Viewer: Hugging Face shows no dataset viewer for private datasets on a free account ("only supported for PRO users
  and Enterprise Hub organizations"). The three configs load with `datasets.load_dataset` from the Hub (26,679,
  20,679 and 6,000 rows), so the viewer should work once the repo is public; it is not checked live.

## 2026-12-09. Check of the writeup's run commands

- No score is governed by this check: the entry, the eval command and every reported score stay as they are.
- run.command in competition/submission.yaml equals finetune.command, and both appear unchanged in
  competition/writeup_material/9_commands.md, competition/SUBMISSION.md and competition/MODEL_CARD.md; every flag
  exists in scenespec/train_plain.py. finetune.eval_command appears unchanged in the same three files; every flag
  exists in scenespec/eval.py. Neither was run.
- Fresh tasks (`m_fresh50`): both commands ran exactly as written from a fresh clone on one Modal H200, the adapter
  read with the Modal secret's token. 34 of 50 for all three lines. This is a smoke check of the commands, not a
  reported result.
- Found, not changed: competition/WRITEUP_DRAFT.md "How to reproduce" still shows the older generic command with
  `--vote`; 9_commands.md gives the training time as about 52 minutes where the manifest says 85.

## 2026-12-09. Demo page stripped to the demo

- Only `scenespec/demo/space/index.html` changed. The endpoint, its limits (3 a day, 15 in all) and the stored
  examples are unchanged. No GPU, no Modal call.
- Removed: the five headline number cards and their caption, the Model / Dataset / Code links and the writeup
  placeholder, the "Try it" heading, the embedded video, "Scenes at scale" with its numbers and gallery, and "Real
  next to sim". The two in-page actions that were anchors ("Show the closest stored example" and the MuJoCo file
  download) are now buttons, so the page has no links. The pictures caption (shape library licence, robot commit) stays.
- Checked locally against a stub endpoint: a stored example loads with badges, failure text and clips; the live box
  sends POST /run with {"sentence": ...} as JSON, which the stub recorded and did not forward. No overflow at 390 px.
- Uploaded to the Space (still private); the downloaded index.html equals the repo page with the endpoint filled in.
  publish_space.py still uploads the gallery and pairs files, which the page no longer reads.

## 2026-12-09. Demo pictures: box fallback kept and stated

- Of the 9 stored examples, only the forks and the lemon (fine-tuned side) match an object in the shape library. The
  library has no toothpaste, carrot or plush toy, and "brush" matches hairbrushes only by title, below the rule's bar.
- Decided with the participant: no generated meshes (they would show more than the checked box, need review, GPU and a
  licence line). Simple per-kind primitives were considered and not done. The box fallback stays.
- The page now says so: the pictures caption names the fallback (a plain box at the exact dimensions the model wrote,
  e.g. the brush, toothpaste and carrot), and each side with no library shape says it under its picture. Page text
  only; republished to the private Space. No Modal call.
- Later the same night: page text cut down at the participant's request (one-line intro, short hint and limits line,
  "Examples:", one-line pictures caption that keeps the box statement and the credits; per-side shape lines and the
  "rejects" lines dropped, since the badges and failure text say it). Republished to the private Space.

## 2026-12-09. Final arm policies shared for Sumanth's demo, in a separate repo

- At the participant's choice the policies go to a new private dataset repo, `Chidera123/arm-policies-v0`, not to the
  entry's repo `Chidera123/gemma4-lora-main-files`, which stays untouched (standing rule: Sumanth's work does not
  touch this repo's HF repos). Sumanth's read token needs access to the new repo; the participant grants that.
- Files: the two final policies of the second neutral test (62.0 and 57.8), `final_nall_s0/s1.npz` from the local
  correction-round folder (identical to round 5; the second test loaded these paths and credits 310 and 289), with a
  config.json each, the code needed to run them (18 files under code/scenespec, including the new
  scenespec/policy/run_one.py), one example scene from the second neutral test, and a README.
- Fresh-folder test on CPU: new venv (Python 3.12, mujoco 3.17.0), download from the HF repo only, Menagerie fetched
  at 370c4396: seed 0 and seed 1 both pass the example scene, 0.4 s per rollout. No GPU, no Modal, no sealed test.
  The weights are not in git.

## 2026-12-10. Writeup published as a private Hugging Face static Space

- index.html and README.md taken unedited from the participant's download, copied to competition/writeup_space/ and
  uploaded to the private static Space Chidera123/writeup. submission.yaml writeup field set to its address.
- Checked logged in: the page and the YouTube embed load. The demo frame (https://chidera123-demo.hf.space) shows a
  Hugging Face 404. Static Spaces are served at <owner>-<name>.static.hf.space; a public static Space also returns
  404 at the plain .hf.space name. Left unedited as instructed; reported to the participant.
- Same day, at the participant's request: layout widened by CSS only (column 680 to 1040 px, three score bars and
  the result pairs side by side, shorter section gaps; page 13,338 to 10,959 px tall at 1459 px wide, no sideways
  scroll at 390 px). Demo frame address changed to https://chidera123-demo.static.hf.space. No wording changed.
- Same day, on the participant's explicit instruction ("make it public"): the demo Space Chidera123/demo was made
  public so the writeup's frame can load it (a private static Space answers 401 to a frame). Checked: the frame now
  shows the demo inside the writeup. The writeup Space, the model, dataset and policy repos stay private. Endpoint
  and its limits unchanged.
- Same day, at the participant's request: demo page restyled to match the writeup (Cormorant Garamond and
  Source Serif 4 fonts, the writeup's palette, dark mode). Only the style block and font links changed; the script,
  endpoint, limits and stored examples are byte-identical to the live Space. Uploaded index.html alone, since
  publish_space refuses a public Space. No live request sent, no GPU or Modal spend.
- Same day, at the participant's request: writeup "What we built" gains one paragraph saying why the scripted arm is
  not part of the pass and why the test is scored out of 229 (71 tasks have no size range to grade against). No
  score or rule changed; both facts were already stated elsewhere on the page.
- 2026-12-11, on the participant's explicit instruction ("make it public"): the writeup Space Chidera123/writeup was
  made public so a teammate (and later the judges) can open it without signing in. The model, dataset and policy
  repos stay private.
- 2026-12-11, at the participant's request: a second, draft writeup layout published as a separate public static
  Space, Chidera123/writeup-v2 (source competition/writeup_v2/). Style modelled on another public entry's look
  (light grotesk sans, mono labels, tabbed benchmarks with a sortable leaderboard) using free Google fonts, not that
  page's licensed font files, code or text. Every number comes from competition/writeup_material (2_leaderboard,
  13_entry_now, 18_api_rows_generated) or the current writeup. The manifest still points at Chidera123/writeup.
- Found while building it: the current writeup's "cost per passing scene" for sol ($0.0098) and grok ($0.0165) are
  per-answer costs; per passing scene on the 1,000 tasks they are $0.0143 (9.71/677) and $0.0224 (12.68/567).
  The draft uses the per-passing figures; the current writeup is unchanged pending the participant.
- Same day: demo page restyled again to match the v2 draft (Inter Tight, Inter, JetBrains Mono; white, pill buttons,
  joined before/after panel). Style block and font links only; everything after the style block is byte-identical to
  the live Space. The same demo Space is embedded by both writeups.

## 2026-12-13. The v2 layout becomes the main writeup

- Participant's instruction: the main writeup (Chidera123/writeup, the address in submission.yaml) shows the v2 page.
  competition/writeup_v2/index.html copied over competition/writeup_space/index.html and uploaded to that Space;
  its README (title, settings) is unchanged. The manifest's writeup field is unchanged. Chidera123/writeup-v2 stays
  up as it was. Numbers on the page are the ones already checked for v2; no score changed.
- Same day, at the participant's request: the problem section rewritten around the four checks (valid output, real
  sizes, fits and not already done, settles), each with why it matters and how many of base Gemma's 182 failed dev
  tasks failed there first (the six first-failed categories grouped: 12 + 4 = 16; 35 + 20 = 55; 90 + 21 = 111; 0),
  plus why a fixed checker rather than a judge model. The dangling "opening example" now names the fork sentence.
  Same change in writeup_v2/index.html; both Spaces updated.
- Same day, at the participant's request: section padding 64 to 40 px; the problem graph's labels shortened to one
  line each (same six categories and counts) so it sits level with the text; the partner tracks restored to the
  original layout and wording (Modal, Firecrawl and Nebius each under its own heading, as in the first writeup),
  with "Spend by platform" and the third-party table back in a section of their own.
- Same day: section order changed to problem, method, live demo, benchmarks, then the rest; numbers and the top bar follow.
- Same day: problem and method say each point once: the four checks and the reason for a fixed checker in the problem section; method's checker card points back to them; the arm note only in method.
- Same day, at the participant's request: a "How we judge" block opens the benchmarks section (the task's scope, in
  and on; the score as the share passing all four checks, one answer each; each set's size and job; how each model is
  prompted; the note that unseen-name size ranges came partly from OpenAI and xAI models). Hero now says "pass all
  four checks"; the leaderboard header says "all four checks" instead of "stages 1 to 3". Repeats removed: the evals
  section keeps only held-out names, no overlap, one sealed run and the clean retrain; the leaderboard, fresh-tasks
  and every-set notes no longer restate the checks, the prompt or the sets; the usefulness section's stat tiles,
  which restated its bullets, are gone. No number changed.
- Same day, at the participant's request: the How-we-judge block removed again (the benchmark section opens with the tabs and leaderboard as before); one short paragraph under the heading says what the benchmark is, and each tab's note again says what its set is for (the dev set's job, the sealed test and Set A facts, the generator and the unseen-name fairness note).
- Same day: nine more repeats removed (each fact kept in one place; see the commit). The partner amounts stay in both the partner headings and the spend table, which the rules ask for.

## 2026-12-13. Demo limits changed on the participant's instruction

- The participant lifted the standing "do not change the endpoint, its limits" rule for this change.
- Per person: 2 live requests a UTC day. A person is the network address Modal's proxy reports (the last hop of
  X-Forwarded-For, which a caller cannot forge: checked, a forged header gives the same code, another machine a
  different one), kept only as a salted hash. People behind one address share the 2; a VPN gets around it.
- The fixed caps of 3 a day and 15 in all are removed. Live runs now go on until the account's credit is spent:
  the front counts 0.25 dollars a live request (a cold start's cost; a warm one is about 0.06) against a budget of
  12 dollars (balance about 12.85 of 230; credits used 217.15), so at least 48 runs. When the budget is spent, or
  Modal refuses to start the GPU, the page says "The demo's GPU credit has run out, so live runs are off. The stored
  examples still work." The 4-a-minute throttle and one GPU container at most stay. Stored answers stay free.
- Page: shows "Your live tries today: N of 2"; a line under the box says objects not in NVIDIA's USDCraft-10K set
  are drawn as a plain box of the same size, and each picture says which it is. Stored examples unchanged.
- Deployed with `modal deploy` (CPU front only, no GPU start, no live request sent).

## 2026-12-13. Submission readiness pass (no score involved)

On the participant's instruction, following the "How to submit" page. No training, data, model weights, eval command
or score changed.

- Pulled Sumanth's merge f9177dc9 (writeup: policy-testing use case, new headline, name "Task-to-Sim"; scenesuite:
  where a failed run stopped). He did not touch competition/submission.yaml or competition/SUBMISSION.md.
- Writeup Space Chidera123/writeup synced to competition/writeup_space/ (both files byte-identical).
- Manifest: trajectories set to the Hub dataset Chidera123/halo-trajectories; partner.url set to the demo Space and
  partner.video to the entry video. finetune.post and final_review left as they were.
- Model and dataset cards: "trained with Halo" now says Halo 1.3.0; the model card's writeup placeholder is the link.
- Trajectories: session folder copied, 39 key values, 13 sk- strings and 77 email addresses replaced with
  [REDACTED]; trufflehog 3.100.1 then reports 0 verified and 46 unverified findings, all read by hand as base64
  image data, commit hashes and UUIDs, left as they are. Uploaded private.
- Checks that FAIL and are not fixed here, because the fix is a history rewrite the participant has to decide:
  five tracked files over 10 MB (scenespec/data/sft_v3u, v5, v6a, v6b, v7 .jsonl) and the changed files since
  base_commit total 478 MB in the tree, 594 MB of blobs in history, 129 MB as a packed bundle, against a 100 MB
  limit. Nothing was made public in this pass.

## 2026-12-13. Branch `submit`: the tree that is handed in (no score involved)

On the participant's instruction. `work` is not changed and nothing is force pushed.

- `submit` is `work` at 5f0db972 with these paths removed from every commit since base_commit (git filter-branch,
  same commit messages, authors and dates): `scenespec/data/sft_v3u.jsonl`, `sft_v5.jsonl`, `sft_v6a.jsonl`,
  `sft_v6b.jsonl`, `sft_v7.jsonl` (each over 10 MB) and `scenespec/media/video_v0`, `video_v4` to `video_v10` (earlier
  cuts of the video). `video_v11`, the final cut, and the small picture folders stay. No result file was removed.
- All of them are in the dataset repo Chidera123/gemma4-lora-main-files at the same paths: the five training files
  were already there with matching SHA-256 (they are listed in scenespec/large_files.json); the 61 earlier video
  files were uploaded today before the rewrite.
- Packed history since base_commit: 128.9 MB on `work`, 45.4 MB on `submit` (git bundle). Largest file 8.9 MB.
- On `submit` only: the three builders that read `sft_v3u.jsonl` and the one that reads `sft_v6b.jsonl` fetch the
  file through `scenespec/large_files.ensure`; the Ministral trial config says how to fetch it; SUBMISSION.md
  points at the published writeup; the dataset card says where the five files are used; `.gitignore` keeps the
  removed paths out; `competition/final_push.sh` and `competition/redact_trajectories.py` are added (not run).
- None of the removed files is read by the training command, the eval command or the fresh-items generator.

## 2026-12-13. Smoke check of `submit` from a fresh clone (logged before it runs)

One Modal job on our own account (`gpu-job`, one H200, cap 1 dollar, timeout 680 s), run from a fresh clone of
`submit`, with the commands as written in the writeup: `make_items --n 50 --seed 20261209`, then the eval command on
those 50 items with the adapter, then the training command with `--max_steps 1` under a 150 s limit to see that it
starts and finds its data. This is a check that the commands still run after the large files were removed, not a
reported result; it changes nothing in the manifest whatever it prints. The same items scored 34 of 50 on all three
lines on 2026-12-09 (`m_fresh50`). The sealed test set is not scored: for the judged eval command only the presence
of its data files and its flags are checked.
- 2026-12-13, outcome (`m_submit50`, fresh clone of `submit` at 8831ab7d, 314 s, about 0.44 dollars): the adapter
  alone, the self-splice and the donor vote each pass 34 of 50, the same as `m_fresh50` on December 9. The training
  command downloaded its 26,679 rows, ran one step and wrote an adapter (return code 0, 73.7 s). Raw lines:
  `scenespec/results/modal/m_submit50.json`. Not a reported result; the manifest is unchanged.
- Same day: trufflehog 3.100.1 over the git history of `submit` since base_commit reports 0 verified and 3
  unverified findings, all 40-character commit hashes. The dataset and model repos were downloaded and scanned
  before going public: no key; 19 email addresses, all placeholders inside the public glaive prompts.
  `solvers_v0/` was removed from the dataset repo on the participant's instruction (the files stay on the
  `solvers-v0` branch).
