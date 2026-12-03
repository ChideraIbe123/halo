# Scene specs from robot task labels with Gemma 4 (draft)

Draft of the public writeup, kept in the private repo. Not published. Every result below is a **dev number**: it
comes from the 182-task dev set or the 75-task second dev set. The frozen test set has not been scored.

Team lead: @ChideraIbe123

Track: `ft-gemma`. Best-use tracks: `modal`, `firecrawl`. Model: `google/gemma-4-26B-A4B-it`.

## The task

A robot task label, such as "put the marker in the box", is turned into a scene a simulator can run. The model
reads the label and writes one JSON object, the scene spec: the object as a box with its size, position and yaw,
and the target as a container or a surface with its size and position. A fixed compiler, not the model, builds a
MuJoCo scene from the spec with a Franka Panda arm and a Robotiq 2F-85 gripper.

The labels are real ones: task strings from the DROID dataset's episode metadata. Of 48,536 distinct strings, a
rule-based parser keeps 4,411 that say "pick or place one rigid object in or on one container or surface".

## The checker

An answer is checked in stages, and each stage is reported separately.

1. Strict JSON with exactly the expected keys, and every number inside the workspace bounds.
2. Geometry: the target kind matches "in" or "on", the gripper can close on the object, the object fits the
   target with 1 cm to spare, the object does not start in the goal, and the object's and the target's sizes lie
   inside a real-life range for that name.
3. The scene compiles in MuJoCo, nothing is welded or collision-free that should not be, and the object rests
   on the table after settling.
4. A scripted pick-and-place controller completes the task. This stage is reported as its own column.

The headline metric is the share of tasks whose single greedy answer passes stages 1 to 3.

The size ranges were reviewed by the participant with Claude's help from general knowledge of object sizes, with
sources scraped through Firecrawl kept beside them. They are not measurements. A size must lie inside its range;
there is no tolerance.

## The data

- Split: object names and object-target pairs are held out by a hash of the name, so a held-out name never
  appears in training. Results are given for seen objects, unseen objects and unseen pairs.
- Dev set: 182 tasks (40 seen object, 82 unseen object over 11 names, 60 unseen pair).
- Second dev set: 75 tasks over 15 further held-out names, 16 real sentences and 59 made by swapping the name
  into a real training sentence.
- Frozen test set: 300 tasks, fixed on the first day. Its size ranges were reviewed blind, before any model
  output existed. Not scored yet.
- Training rows are model answers that pass every checker stage. They were written by `openai: gpt-6.2-sol`, by
  base Gemma with a few-shot prompt, and by our own earlier adapters; each row records which. The v3 set has
  4,316 rows over 146 object names, at most 60 rows per name; 2,558 rows use swapped sentences.

## Method

Halo 1.3.0 supervised fine-tuning with LoRA on the attention projections (rank 64, alpha 128, q/k/v/o), one
H200, batch 4, 2 epochs, learning rate 1e-4 with cosine decay, seed 0. One training run per version.

## Dev results

All numbers: percent of tasks passing stages 1 to 3, one greedy try, 95 percent Wilson intervals in brackets.

Dev set, 182 tasks:

| Method | All | Seen object | Unseen object | Unseen pair |
|---|---|---|---|---|
| Template (one fixed box) | 20.9 | 37.5 | 25.6 | 3.3 |
| Lookup of training sizes by name | 65.4 | 95.0 | 30.5 | 93.3 |
| Base Gemma | 29.7 [23.5, 36.7] | 27.5 | 30.5 [21.6, 41.1] | 30.0 |
| Base Gemma, few-shot, earlier examples | 65.9 [58.8, 72.4] | 70.0 | 70.7 [60.1, 79.5] | 56.7 |
| Base Gemma, few-shot, strict examples | 62.6 [55.4, 69.3] | 62.5 | 63.4 [52.6, 73.0] | 61.7 |
| Teacher (gpt-6.2-sol) | 65.4 [58.2, 71.9] | 45.0 | 67.1 [56.3, 76.3] | 76.7 |
| Tuned v2 (39 object names) | 73.1 [66.2, 79.0] | 90.0 | 53.7 [42.9, 64.0] | 88.3 |
| **Tuned v3 (146 object names)** | **76.9 [70.3, 82.4]** | 85.0 | 61.0 [50.2, 70.8] | 93.3 |
| Tuned v4 (v3 plus a size hint, two passes) | 76.4 [69.7, 82.0] | 85.0 | 59.8 [48.9, 69.7] | 93.3 |

Second dev set, 75 tasks over 15 held-out names:

| Method | All | Without names whose range has no source (55 tasks) |
|---|---|---|
| Base Gemma, few-shot, earlier examples | 42.7 [32.1, 53.9] | 45.5 |
| Tuned v2 | 62.7 [51.4, 72.7] | 61.8 |
| Tuned v3 | 66.7 [55.4, 76.3] | 61.8 |
| Tuned v4 | 62.7 [51.4, 72.7] | 56.4 |

The two unseen sets pooled, 26 names and 157 tasks:

| Method | Passes | Object size inside its range | All other checks pass |
|---|---|---|---|
| Base Gemma, few-shot, earlier examples | 57.3 [49.5, 64.8] | 84.1 | 66.9 |
| Tuned v2 | 58.0 [50.1, 65.4] | 67.5 | 84.7 |
| Tuned v3 | 63.7 [55.9, 70.8] | 72.6 | 87.9 |

What the tables say:

- Fine-tuning beats base Gemma by 47 points on the dev set (76.9 against 29.7).
- On seen names a lookup table does as well or better (95.0), so the claim rests on unseen names.
- On unseen names the tuned model and the few-shot prompt fail in opposite ways. The prompt gets the object's
  size right more often; the tuned model gets everything else right more often.
- On the first dev set's 11 unseen names the prompt is ahead (70.7 against 61.0). On the second dev set's 15 names
  the tuned model is ahead (66.7 against 42.7). Pooled, v3 leads by 6 points with overlapping intervals.
- The tuned model beats its teacher on the dev set (76.9 against 65.4).

## What did not work

- **More object names.** Going from 39 to 146 training names (v2 to v3) was meant to fix unseen names. It moved
  unseen objects from 53.7 to 61.0 on the dev set, with overlapping intervals, and almost all of that is one name
  (carrot). Seen objects fell from 90.0 to 85.0, because the cap of 60 rows per name cut the common names. On
  names such as fork, chopstick and toothbrush the model still writes the size of a similar training name.
- **Training with a size hint.** In v4 every prompt carries a size guess from the base model, and the eval asks
  the base model for the hint first. v4 did not beat v3 (76.4 against 76.9). It follows a correct hint in 19
  percent of answers and a wrong one in 5 percent: it learned to ignore the line, because the training answers
  did not depend on it.
- **The size-tolerance question.** At a tolerance of 15 percent v2 gains 22 points on unseen objects and v3
  gains 5. The official tolerance stays zero.

## Inference wrappers that were tested and not adopted

None of these uses a reference size at inference. The rule for adopting one was fixed first: it had to beat v3
on the first dev set's unseen objects, on the second dev set, and on all 257 dev tasks. None did.

| Variant | Dev set, unseen object | Second dev set | All 257 dev tasks |
|---|---|---|---|
| Tuned v3, one greedy answer | 61.0 | 66.7 | 190 |
| Pick among six sampled answers by closeness to a size guess from the base model | 68.3 | 62.7 | 196 |
| Few-shot prompt's object size put into v3's scene, for names not in training | 82.9 | 58.7 | 202 |
| Median of v3's size, the few-shot size and the base model's guess, put into v3's scene | 86.6 | 66.7 | 211 |
| Adapter at 0.75 strength | 63.4 | 70.7 | 186 |

The median version helps a great deal on the first dev set and ties on the second. Lowering the adapter's strength
helps on unseen names and costs more on the rest. The tuned model and the prompt are right about different
objects' sizes, and no fixed rule we tried picks the right one on both sets.

## Test results

Empty. The test set is scored once, at the end.

## How to reproduce

One command scores a model on a task file, on one GPU in the stock Halo image, installing nothing:

```bash
python -m scenespec.eval --data <tasks.jsonl> --seed 0 --bootstrap_mujoco [--adapter <adapter folder or Hub id>]
```

Without `--adapter` it scores base Gemma. MuJoCo wheels and robot models are fetched into a temporary folder and
checked against pinned SHA-256 digests; if that fails the score covers stages 1 and 2 and says so. One try is
greedy, so the three seeds give the same score. On the dev set the command reproduced the saved scores exactly.

## Third-party models and data

- `google/gemma-4-26B-A4B-it`, revision 4d7ae498, the base model.
- `openai: gpt-6.2-sol`: teacher answers for training rows, and reading sizes out of web pages.
- DROID episode metadata: the task strings.
- MuJoCo 3.17.0 and MuJoCo Menagerie at commit 370c4396 (Franka Panda, Robotiq 2F-85).
- LVIS v1 category list and the YCB object table (arXiv:1502.03143, Table II): sources of object names and sizes.
- White Circle Halo 1.3.0: training.

## Platforms used

All figures are from the three project logs. Dollar figures are estimates unless marked as a dashboard reading.

- **Modal.** Everything on a GPU ran here: 4 fine-tuning runs and one smoke test, every inference run for
  scoring and for proposing training rows, the live tests of the eval command, plus CPU jobs for checker runs in
  parallel and private backups. Hardware: one H200 per run; CPU containers of 2 to 4 cores. The dashboard read
  24.02 dollars used of 30 at 16:20 on 2 December; with the v4 run after it, about 27 dollars. Long jobs are
  launched detached and write their result to a Modal Volume, so a dropped connection does not lose them.
- **Firecrawl.** Web search with page text for real object sizes: 575 searches, 6,269 credits. The pages feed the
  size ranges the checker uses. A reader keeps a size only when a verbatim quote from the page supports it, and
  converts units in code. The participant reviewed every range.
- **OpenAI.** Teacher answers and page reading: about 71 dollars by token count; the dashboard read 43.42 at
  11:30 on 2 December, before the last teacher run.
- **Hugging Face.** Private backups of each adapter and training set. Nothing is public yet.

## Limits

- One training run and one seed per version. Most differences between tuned versions are inside the intervals.
- The size ranges are reviewed estimates, not measurements.
- Every object is a box. Balls, lids and soft things are out of scope, and four thin names get no verdict from
  the controller stage.
- 59 of the 75 second-dev tasks are swapped sentences.
