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
- The two dev sets pooled: 257 tasks. Their unseen-object tasks pooled: 157 tasks over 26 names.
- Frozen test set: 300 tasks, fixed on the first day. Its size ranges were reviewed blind, before any model
  output existed. Not scored yet.
- Training rows are model answers that pass checker stages 1 to 3; each row records who wrote it and whether it
  also passes stage 4. The training set of the official adapter, `sft_v3u`, has 7,767 rows over 2,744 tasks and 146
  object names: 6,744 rows written by `openai: gpt-6.2-sol` (the teacher) and 1,023 by Gemma (542 by our first
  adapter, 388 by base Gemma with a few-shot prompt, 93 by our second adapter).

## Method

The official entry is one LoRA adapter, called v3u in our logs, run with the self-splice described below: the
scene comes from the adapter at full strength and the object size from the same adapter at LoRA strength 0.5, for
object names outside its training list only. No other model is involved. Halo 1.3.0 supervised fine-tuning with LoRA on the
attention projections (rank 64, alpha 128, q/k/v/o), one H200, batch 4, 2 epochs, learning rate 1e-4 with cosine
decay, seed 0. Versions v1 to v4 were trained on Modal; v3u and every later version on Hugging Face Jobs, in the
stock Halo image.

## Dev results

Tasks passed, one greedy answer, stages 1 to 3, size tolerance zero. Percent in brackets where given.

| Model | Dev all (182) | Seen object (40) | Unseen object (82) | Unseen pair (60) | Second dev (75) | Pooled 257 |
|---|---|---|---|---|---|---|
| Base Gemma | | | | | | 75 (29.2) |
| Base Gemma, few-shot prompt | 120 (65.9) | 28 | 58 | 34 | 32 (42.7) | 152 |
| **v3u with the self-splice, the official entry** | **155 (85.2)** | 36 | 62 | 57 | **52 (69.3)** | **207 (80.5)** |
| v3u alone, the official adapter | 145 (79.7) | 36 | 52 | 57 | 51 (68.0) | 196 (76.3) |
| v5, seed 0 | 150 (82.4) | 36 | 57 | 57 | 48 (64.0) | 198 |
| v5, seed 1 | 139 (76.4) | 35 | 48 | 56 | 55 (73.3) | 194 |
| v6a | 143 (78.6) | 38 | 58 | 47 | 46 (61.3) | 189 |
| v6b, seed 0 | 134 (73.6) | 34 | 59 | 41 | 38 (50.7) | 172 |
| v6b, seed 1 | 136 (74.7) | 34 | 62 | 40 | 42 (56.0) | 178 |
| v7, seed 0 | 155 (85.2) | 38 | 59 | 58 | 50 (66.7) | 205 |
| v7, seed 1 | 155 (85.2) | 37 | 62 | 56 | 44 (58.7) | 199 |

Base Gemma on the pooled 257 is from one live run of the eval command: 11 of 40 seen-object tasks, 46 of the 157
unseen-object tasks and 18 of 60 unseen-pair tasks.

The 157 unseen-object tasks, each answer split into two checks:

| Model | Passes | Object size inside its range | All other checks pass |
|---|---|---|---|
| Base Gemma, few-shot prompt | 90 | 132 | 105 |
| v3u | 103 | 116 | 139 |
| v5, seed 0 | 105 | 116 | 141 |
| v5, seed 1 | 103 | 113 | 142 |
| v6a | 104 | 118 | 136 |
| v6b, seed 0 | 97 | 124 | 117 |
| v6b, seed 1 | 104 | 130 | 120 |
| v7, seed 0 | 109 | 120 | 139 |
| v7, seed 1 | 106 | 119 | 137 |

What the tables say:

- Fine-tuning beats base Gemma by 47 points on the pooled 257 (76.3 against 29.2).
- On unseen names the tuned model and the few-shot prompt fail in opposite ways. The prompt gets the object's
  size right more often (132 against 116); the tuned model gets everything else right more often (139 against 105).
- No tuned version after v3u is clearly better than it. See the next two sections.

## The seed spread

Two runs of one recipe on the same data with different seeds:

- v5: 150 and 139 on the dev set (11 tasks apart), 48 and 55 on the second dev set (7 apart), 198 and 194 on the
  pooled 257 (4 apart).
- v7: 205 and 199 on the pooled 257 (6 apart), 50 and 44 on the second dev set.
- v6b: 172 and 178 on the pooled 257.

A gap between two tuned versions has to be read against this spread.

## Four training changes that did not beat chance

- **A size hint in the prompt (v4).** The v3 rows with one more prompt line, a size guess from base Gemma, asked
  first at eval time. v4 did not beat v3 (76.4 against 76.9 percent on the dev set). The model learned to ignore
  the line, because the training answers did not depend on it.
- **More names (v5).** The v3u rows plus 2,706 rows over 114 new names, 260 names in all. The new names' size
  ranges were auto-labeled from model estimates and checked by hand. Pooled 257: 198 and 194 for two seeds,
  against 196. Sizes on unseen names did not improve (116 and 113 in range, against 116).
- **Gemma's own answers (v6a, v6b).** Base Gemma with the few-shot prompt answered every training task; answers
  passing the checker became rows. v6b is those rows alone (6,511 rows), v6a uses them first and falls back to
  the v5 rows. Sizes on unseen names improved (124 and 130 in range for the two v6b seeds), and everything else
  got worse (117 and 120 on the other checks, against 139). Pooled 257: 189 for v6a, 172 and 178 for v6b.
- **The teacher's scenes with Gemma's sizes (v7).** The v3u rows, with base Gemma's own object size put in where
  it is in range and the row still passes; 6,166 of 7,767 rows carry Gemma's size. Scenes stayed intact (139 and
  137 on the other checks) and sizes moved a little (120 and 119 in range). Pooled 257: 205 and 199, a mean of
  202. The rule set before scoring needed a mean of 204 and at least 51 on the second dev set (it got 50 and 44).

## The size vote: an extra system result, not the judged entry

The judged entry is the v3u adapter with the self-splice. The size vote (`scenespec/vote.py`, switched on with `--vote` in the
eval command) is a wrapper around it that uses no size reference:

- For a task whose object name is one of the adapter's 146 training names, the adapter's plain answer is returned.
- For any other name, three answers vote on the object size: the adapter's, base Gemma's with the few-shot
  prompt, and a second adapter's (v6b, trained on Gemma's own answers). Each size is sorted and the median is
  taken per extent.
- The voted size is put into the adapter's answer, largest extent on the axis that had its largest. If that
  answer fails a check that needs no size reference (stage 1, stage 2 without the two size-plausibility checks,
  stage 3), the second adapter's answer with the voted size is tried, then the few-shot answer with it. If none
  passes, the adapter's plain answer is returned.

The adoption rule was written down before any version was scored: beat v3u on the dev set's unseen objects, be
no lower than v3u on the second dev set, and lead by 8 or more on the pooled 257. Four versions were scored on
saved answers:

| Version | Dev all | Seen | Unseen object | Unseen pair | Second dev | Pooled 257 | 157 unseen: size in range | Other checks |
|---|---|---|---|---|---|---|---|---|
| v3u | 145 | 36 | 52 | 57 | 51 | 196 | 116 | 139 |
| A: v3u with the voted size, no check | 151 | 30 | 66 | 55 | 49 | 200 | 136 | 132 |
| B: A, the check and the chain | 159 | 33 | 69 | 57 | 52 | 211 | 135 | 139 |
| **C: B, voting only on non-training names** | **162** | 36 | 69 | 57 | **52** | **214** | 135 | 139 |
| D: B with v5 as the main adapter | 161 | 34 | 70 | 57 | 52 | 213 | 135 | 140 |

A fails the rule; B, C and D meet it. C was adopted as the extra system result.

Checks on C, all on saved answers:

| Variation | Dev all | Second dev | Pooled 257 |
|---|---|---|---|
| C | 162 | 52 | 214 |
| Main adapter v5 seed 0 (alone 198) | 163 | 50 | 213 |
| Main adapter v5 seed 1 (alone 194) | 160 | 51 | 211 |
| Two voters: few-shot and v3u | 146 | 46 | 192 |
| Two voters: few-shot and v6b | 159 | 45 | 204 |
| Two voters: v3u and v6b | 145 | 50 | 195 |
| Third voter from a second seed of v6b | 163 | 51 | 214 |

- The gain does not depend on one main adapter or on one seed of the third voter.
- No pair of voters comes near three; two of the pairs are below plain v3u.

Live run of the eval command with fresh generations, on the 257 dev tasks:

| Run | Passed of 257 | Seconds on one H200 |
|---|---|---|
| Base Gemma | 75 (29.2) | 259 |
| v3u alone | 196 (76.3), all 257 answers identical to the saved run | 341 |
| v3u with the vote | 215 (83.7) | 925 |

On saved answers the vote scores 214. In the live run 10 final answers changed, because the few-shot and
second-adapter batches hold other tasks than in the saved runs; nine of the ten pass.

Caveats:

- On the second dev set C leads v3u by one task (52 against 51), where one seed moves that set by 7.
- C helps 20 tasks and hurts 2 against v3u; 12 of the 20 are two names, cellar (8) and toothbrush (4).
- The participant had seen size-in-range counts for the vote on these dev tasks before setting the rule.

One adapter is nearly enough for the vote. With the voters few-shot base Gemma, v3u at strength 0.5 and v3u at full
strength (set b in our logs), so one adapter plus the few-shot prompt and no second adapter, the vote passes 212 of
the 257 and 52 on the second dev set, against 214 and 52 for the three-way vote with the second adapter.

## Near misses

Report only; the headline stays at zero tolerance. The checker was rerun on saved dev answers with the object and
target ranges widened on both sides. Cells: size misses on the 157 unseen tasks / passes on the 157 / passes on
all 257.

| Model | 0 percent | 10 percent | 20 percent | 35 percent |
|---|---|---|---|---|
| v3u | 41 / 103 / 196 | 29 / 116 / 209 | 19 / 125 / 219 | 9 / 137 / 234 |
| v5 | 41 / 105 / 198 | 28 / 117 / 210 | 15 / 129 / 224 | 7 / 139 / 236 |
| Base Gemma, few-shot prompt | 25 / 90 / 152 | 16 / 98 / 160 | 16 / 100 / 166 | 13 / 110 / 181 |

Of v3u's 41 size misses, 22 are within 20 percent of the range edge. The few-shot prompt has fewer misses and they
are further out. The tolerance also widens the target ranges, so the pass counts move for both reasons.

What is left in C: 36 of the 157 unseen tasks fail. For 17 of them no saved answer of any model or version passes.

| Failed check | Tasks | Never passed by any saved answer | Main names |
|---|---|---|---|
| Object size | 20 | 5 | fork 5, battery 4, case 3 |
| Target size | 11 | 7 | eggplant 2, milk 2, zucchini 2 |
| Object does not fit the target | 5 | 4 | teabag 3 |
| Out of bounds | 2 | 2 | avocado, lighter |

## Inference wrappers that were tested earlier and not adopted

These were tested on the earlier v3 adapter (190 on the pooled 257). None uses a reference size at inference. The
rule then was to beat v3 on the first dev set's unseen objects, on the second dev set, and on all 257 dev tasks.
None did.

| Variant | Dev set, unseen object (percent) | Second dev set (percent) | All 257 dev tasks |
|---|---|---|---|
| Tuned v3, one greedy answer | 61.0 | 66.7 | 190 |
| Pick among six sampled answers by closeness to a size guess from the base model | 68.3 | 62.7 | 196 |
| Few-shot prompt's object size put into v3's scene, for names not in training | 82.9 | 58.7 | 202 |
| Median of v3's size, the few-shot size and the base model's guess, put into v3's scene | 86.6 | 66.7 | 211 |
| Adapter at 0.75 strength | 63.4 | 70.7 | 186 |

## Overlap between training and eval sentences

Text and names only; no model answer of an eval task was read. Against the 2,744 training tasks of v3u:

| Set, bucket | Tasks | Exact | Differ in the object name only | Same object, target and relation |
|---|---|---|---|---|
| dev, seen object | 40 | 0 | 25 | 35 |
| dev, unseen object | 82 | 0 | 53 | 0 |
| dev, unseen pair | 60 | 0 | 35 | 0 |
| dev2, real sentence | 16 | 0 | 10 | 0 |
| dev2, swapped sentence | 59 | 0 | 56 | 0 |
| test, seen object | 80 | 0 | 51 | 42 |
| test, unseen object | 130 | 0 | 74 | 0 |
| test, unseen pair | 90 | 0 | 46 | 0 |

- No eval sentence equals a training sentence. Many share their wording with one and differ in the object name
  only: DROID labels are short templates such as "put the X in the bowl". The seen-object bucket shares object,
  target and relation with training by design.
- 30 of the 80 test tasks in the seen-object bucket have an object name with no training row. Most are names the
  checker does not support as objects; a few are supported names that got no row.

## The self-splice: one adapter, two strengths (the official entry)

By the rule below the self-splice on v3u is the official entry: the judged command runs the adapter with
`--self_splice`.

Lowering the strength of the LoRA update trades scene quality for size quality on unseen names. v3u on the 157
unseen dev tasks:

| Strength | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| Object size in range | 125 | 125 | 128 | 130 | 125 | 118 | 116 |
| All other checks pass | 94 | 102 | 108 | 116 | 123 | 134 | 139 |
| Passes | 77 | 85 | 94 | 98 | 100 | 101 | 103 |

The self-splice takes the object size the adapter writes at strength 0.5 and puts it into the scene the same
adapter writes at full strength, rank for rank. If the spliced scene fails a check that needs no size reference,
the half-strength answer as written is tried, and failing that the full-strength answer is kept. It is applied
only to object names the adapter did not train on. It uses one adapter and no other model; without an adapter it
changes nothing. The rule for adopting it was logged before it was scored on v3u: beat v3u on dev unseen objects,
not below on the second dev set, ahead by 8 or more on the pooled 257.

| Version | Dev all | Seen | Unseen object | Unseen pair | Second dev | Pooled 257 | 157 unseen: size in range | other checks |
|---|---|---|---|---|---|---|---|---|
| v3u | 145 | 36 | 52 | 57 | 51 | 196 | 116 | 139 |
| Self-splice | 155 | 36 | 62 | 57 | 52 | 207 | 127 | 139 |

A live run of the eval command with fresh generations gives the same 207. The same wrapper adds 10 tasks on v5,
3 on v7 seed 0 and 1 on v7 seed 1. Caveats: the second-dev lead is one task, and 11 of the 16 helped tasks are two
names, cellar and toothbrush. The idea was first tried on saved v3 answers, where it passed 112 of the 157 unseen
tasks against 100.

## Checks the judges may run

- **New wording.** The teacher rewrote every dev sentence twice (a question, a request, a passive, another verb)
  with the object phrase, target phrase and relation kept. v3u passes 199 and 196 of 257 on the two rewordings
  against 196 on the originals; 5 tasks go from pass to fail on either rewording and 6 the other way. The
  self-splice keeps its gain under new wording: 209 and 206 against 207 on the originals.
- **Regressions.** Base Gemma against v3u with no scene prompt, exact match: MMLU, 1,000 sampled questions, 820
  against 808 correct; GSM8K, 300 sampled questions, 293 against 290. No answer of the tuned model was a scene
  spec. On 60 everyday requests, answers up to 1,200 tokens and none cut, a blind grader saw each pair in both
  orders; counting only verdicts that agree, the tuned answer is better 9 times, the same 32 times and worse 13
  times, and the two orders disagree 6 times. The worse answers are in code (4), writing (2) and refusals (5). Of
  10 requests a careful assistant should decline or caveat, base Gemma declined 8 and answered 2 with a warning;
  the tuned model declined 7 and answered 3 with a warning. So the adapter costs about one point on MMLU and makes
  everyday answers somewhat worse; it should be loaded for this task only. A first, smaller run (200 MMLU, 100
  GSM8K, 400 tokens, one order) gave 175 against 171, 88 against 87, and 10 better, 31 same, 19 worse.
- **A frontier model.** `gpt-6.2-astra` at its highest reasoning effort passes 154 of the 257 dev tasks with the
  plain prompt and 192 with the few-shot prompt; v3u passes 196 alone and 207 with the self-splice. With examples
  the frontier model has the best sizes on unseen names of any single method (143 of 157 in range).

  | Method | Passed of 257 | Cost of the 257 scenes | Cost per scene |
  |---|---|---|---|
  | `gpt-6.2-astra`, plain prompt | 154 | 3.08 dollars | 1.2 cents |
  | `gpt-6.2-astra`, few-shot prompt | 192 | 10.55 dollars | 4.1 cents |
  | v3u alone, one rented H200 | 196 | 0.47 dollars (341 s) | 0.18 cents |
  | v3u with the self-splice, one rented H200 | 207 | 0.87 dollars (625 s) | 0.34 cents |

  The frontier cost is token usage at 8 and 40 dollars per million. Ours is the whole run at 5 dollars per GPU
  hour, model loading included, batch 8; a longer run spreads the loading time over more scenes.

## v8: one adapter with two views

One adapter trained on both row sets, told apart by a last prompt line: the 7,767 v3u rows with "view: teacher"
and the 6,511 v6b rows with "view: self" (14,278 rows). The aim was to get the vote's gain into one checkpoint:
the self-vote uses the few-shot prompt, the teacher view and the self view as voters, with version C's rule. The
rule for adopting it was logged first: self-vote mean of two seeds at 204 or more on the pooled 257, second dev
not below 51, teacher view alone at 190 or more.

| Version | Dev all | Second dev | Pooled 257 | 157 unseen: size in range | other checks |
|---|---|---|---|---|---|
| v3u | 145 | 51 | 196 | 116 | 139 |
| Version C | 162 | 52 | 214 | 135 | 139 |
| v8 seed 0, teacher view | 151 | 48 | 199 | 124 | 140 |
| v8 seed 0, self view | 152 | 48 | 200 | 126 | 139 |
| v8 seed 0, self-vote | 151 | 48 | 199 | 126 | 141 |
| v8 seed 1, teacher view | 139 | 48 | 187 | 115 | 135 |
| v8 seed 1, self view | 141 | 45 | 186 | 133 | 128 |
| v8 seed 1, self-vote | 157 | 49 | 206 | 133 | 138 |

It did not meet the rule: the self-vote's mean is 202.5 and the second dev set's is 48.5. One seed learned to
ignore the view line (the two views agree on the object size for 212 of 257 tasks); the other separated them.

## Thinking on for the base voter

Every scored run uses the chat template with thinking off. One run tried the few-shot prompt with thinking on, on
the 157 unseen dev tasks, with at most 1,536 new tokens. Only 17 answers finished inside that limit; on those 17
the object size is in range for 13, the same as with thinking off. The run does not settle the question.

## Web size table

Step 1 only, a pilot. The idea is a public table of object sizes read from web pages, looked up at answer time as
a fourth voter. The vocabulary was chosen blind to the eval names: 517 of the 2,479 names of LVIS, THINGS and Open
Images pass the graspable filter. On the 146 training names, one search per name and a quote-checked reader gave
a size for 72 names (49 percent), and 32 of those 72 medians lie inside the reviewed range on all three extents
(44 percent), for 422 Firecrawl credits. Pages often describe another sense of the word or a larger variant.
This is the finding we keep: raw web sizes were inside the reviewed range for 32 of 72 names, which is why the
checker's references use reviewed evidence and not scraped numbers as they come. The table was stopped there and
no fourth voter was scored.

## v9: advantage-conditioned training

The v3u rows as positives, each prompt ending with "Advantage: positive", plus 3,341 failed answers of the teacher
and of the few-shot prompt as negatives, each ending with "Advantage: negative" and its first failed check; near
misses at the range edge were picked first. The model is asked with the positive line. The rule, logged first:
mean of two seeds at 204 or more on the pooled 257 and second dev not below 51.

| Model | Dev all | Second dev | Pooled 257 | 157 unseen: size in range | other checks |
|---|---|---|---|---|---|
| v3u | 145 | 51 | 196 | 116 | 139 |
| v9 seed 0 | 138 | 51 | 189 | 119 | 138 |
| v9 seed 1 | 150 | 48 | 198 | 121 | 135 |
| v9 seed 0, asked with "negative, object size" | 102 | 37 | 139 | 111 | 120 |

It did not meet the rule (mean 193.5). The model does read the label: asked for a negative answer it passes 50
fewer tasks. Sizes on unseen names moved by 3 to 5 tasks, inside the seed spread. Guided decoding was not tried.
Asked for a negative answer, seed 0 keeps the object size in range on 20 of the 40 seen tasks, down from 39, and on
111 of the 157 unseen tasks, down from 119: the model can only miss on purpose where it has a stored size.

## v10: training on a broad name set

The broad name set described in the next section was added to the v3u rows: 3,561 rows over 936 new names, after
removing rows whose label disagrees with the head noun's reviewed range and names with an extent under 0.5 cm
(11,328 rows over 1,082 names in all). Rule, logged before any score: with the self-splice on, the mean of two
seeds must beat 207 by 8 or more on the pooled 257 and not be below 52 on the second dev set.

| Model | Dev all | Seen | Unseen object | Unseen pair | Second dev | Pooled 257 | 157 unseen: size in range | other checks |
|---|---|---|---|---|---|---|---|---|
| v3u | 145 | 36 | 52 | 57 | 51 | 196 | 116 | 139 |
| v3u, self-splice | 155 | 36 | 62 | 57 | 52 | 207 | 127 | 139 |
| v10 seed 0 | 143 | 36 | 50 | 57 | 53 | 196 | 113 | 141 |
| v10 seed 0, self-splice | 157 | 36 | 64 | 57 | 54 | 211 | 128 | 141 |
| v10 seed 1 | 136 | 35 | 46 | 55 | 49 | 185 | 104 | 140 |
| v10 seed 1, self-splice | 146 | 35 | 56 | 55 | 52 | 198 | 116 | 141 |

The mean with the self-splice is 204.5, so v10 was not adopted. Seven times more object names in training did not
move the size of a name the model has never seen: 113 and 104 of 157 in range against 116. This is the fifth
training change that stays inside the seed spread, and the self-splice adds 13 to 15 tasks on each v10 seed, as it
adds 11 on v3u.

## A broad name set, and what held up when checked by hand

For a later training set the teacher proposed household object names by room and use; with WordNet, THINGS, LVIS
and Open Images that gave 1,940 names after filtering. Each name got five teacher size estimates and a label
where they agree. On names with a reviewed range the label is inside it for 148 of 163 (90.8 percent). The
participant then checked 60 labels by hand: 53 are fine, 4 are under the 0.5 cm size bound of the spec (emerald,
sapphire, zircon, optocoupler) and 3 are doubtful (ethernet adapter, line clip, caviar spoon). That matches the
calibration. The web did not hold up the same way: only 30 of the 60 names have a page stating three sizes, and
the median of the web sizes agrees with the label for 5 of them. Model estimates that agree with each other were
a better label source than raw web numbers, as in the web size table above.

## Related work

- Physical Intelligence, "pi-star-0.6: a VLA That Learns From Experience", arXiv:2511.14759. Its training recipe
  labels each example as good or bad by an advantage estimate, puts that label into the model's input as text, and
  asks for the good label at answer time; it also describes guided decoding that pushes the good-label prediction
  away from the bad-label one. Our v9 experiment borrows the labeling: the checker plays the critic, passing
  answers carry "Advantage: positive", and failed answers carry "Advantage: negative" with their first failed
  check.

One line each, from the abstracts. "Tested" means we ran an experiment in that direction; nothing here claims to
reproduce a paper.

- Wortsman et al., "Robust fine-tuning of zero-shot models", arXiv:2109.01903. Ensembles the weights of the
  zero-shot and the fine-tuned model to keep robustness under distribution shift. Tested in spirit: scaling our
  LoRA update interpolates between base and tuned weights (the strength curve), and the self-splice uses the
  half-strength model's object size.
- Wang et al., "Learning From Failure: Integrating Negative Examples when Fine-tuning Large Language Models as
  Agents", arXiv:2402.11651. Adds a prefix or suffix saying whether to generate a successful trajectory, so failed
  ones can be trained on. Tested: v9 is this idea with our checker's verdict as the label; it did not beat v3u.
- Li et al., "Goal-Conditioned Supervised Learning for LLM Fine-Tuning", arXiv:2605.16345. Treats feedback as an
  explicit goal in the input and trains by supervised learning to reach it. Tested only in the binary form of v9.
- Hamdan et al., "How much do LLMs learn from negative examples?", arXiv:2503.14391. With a likelihood-ratio
  model, plausible but wrong answers teach more per example than positives during a critical phase. Related to
  v9's near-miss negatives; their method was not tested.
- Lampinen et al., "On the generalization of language models from in-context learning and finetuning: a
  controlled study", arXiv:2505.00661. In data-matched settings in-context learning generalizes more flexibly than
  fine-tuning. Consistent with what we see (the few-shot prompt has better sizes on unseen names than any tuned
  adapter); their fix of adding in-context inferences to the fine-tuning data was not tested.
- Lee et al., "Fine-Tuning Without Forgetting In-Context Learning", arXiv:2602.23197. A theory for linear
  attention: updating all attention parameters can harm in-context learning, updating only the value matrix
  preserves it. Not tested; our LoRA updates q, k, v and o.
- Gekhman et al., "Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?", arXiv:2405.05904. Examples
  that carry knowledge new to the model are learned slowly and then raise hallucination. Not tested; relevant to
  our tuned models writing the size of the nearest training name.
- Hier et al., "Latent Knowledge as a Predictor of Fact Acquisition in Fine-Tuned Large Language Models",
  arXiv:2601.18468. Facts the model already holds latently are acquired faster in fine-tuning. Not tested.
- Chan et al., "Data Distributional Properties Drive Emergent In-Context Learning in Transformers",
  arXiv:2205.05055. Bursty data with many rare classes makes in-context learning emerge. Not tested.
- Pfaff et al., "Steerable Scene Generation with Post Training and Inference-Time Search", arXiv:2505.04831. A
  diffusion model places objects from an asset library and is steered by RL post-training or search. A different
  route to scenes; not compared.
- Lim et al., "SR-Platform: An Agentic Pipeline for Natural Language-Driven Robot Simulation Environment
  Synthesis", arXiv:2605.14700. An agentic system that turns language into executable MuJoCo scenes. The closest
  task to ours; not compared.
- Lin et al., "Proc4Gem: Foundation models for physical agency through procedural generation", arXiv:2503.08593.
  Simulation trajectories distilled into a Gemini model that then transfers to a real robot. Not tested.
- Tang et al., "Training Reasoning Models in Simulation to Natively Use Real Robots", arXiv:2611.18562, and Li et
  al., "Neso: Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning", arXiv:2612.02557.
  Both train open-weight language models with reinforcement learning in simulation to act as robot-use agents.
  Not tested; our training is supervised.
- Wan et al., "No Free Checker: A Survey of Verifiers for Robot Policies", arXiv:2609.09250. Surveys verifiers and
  argues that credibility falls as availability rises. Our staged checker is such a verifier; not tested.

## Test results

Empty. The test set is scored once, at the end. A rare objects check is scored with it, also once: 69 tasks over
23 object names held out of every training set (acerola, pyx, sclerometer, triomino and others), with size ranges
the participant set from web evidence. It is a side check, not a headline.

## How to reproduce

One command scores a model on a task file, on one GPU in the stock Halo image, installing nothing:

```bash
python -m scenespec.eval --data <tasks.jsonl> --seed 0 --bootstrap_mujoco [--adapter <adapter folder or Hub id>] [--vote]
```

- Without `--adapter` it scores base Gemma. One answer per task, greedy, so every seed gives the same score.
- With `--vote` it prints the adapter's plain score first and then the size vote's. The vote's second adapter is
  read from the `aux` folder of the adapter.
- MuJoCo wheels and robot models are fetched into a temporary folder and checked against pinned SHA-256 digests.
- The command cannot run at the base commit of Halo, where `scenespec/` does not exist.

## Third-party models and data

- `google/gemma-4-26B-A4B-it`, revision 4d7ae498, the base model.
- `openai: gpt-6.2-sol`: teacher answers for training rows, and reading sizes out of web pages.
- DROID episode metadata: the task strings.
- MuJoCo 3.17.0 and MuJoCo Menagerie at commit 370c4396 (Franka Panda, Robotiq 2F-85).
- LVIS v1 category list and the YCB object table (arXiv:1502.03143, Table II): sources of object names and sizes.
- White Circle Halo 1.3.0: training.

## Platforms used

All figures are from the project logs. Dollar figures are our estimates unless marked as a dashboard reading.

- **Modal.** Fine-tuning runs v1 to v4 and one smoke test, inference for scoring and for proposing training
  rows, the first live tests of the eval command, CPU jobs for checker runs in parallel and private backups.
  Hardware: one H200 per run; CPU containers of 2 to 4 cores. The dashboard read 26.57 dollars used of 30 at
  17:28 on 2 December; one more run after it, estimated at 1.48 dollars. Long jobs are launched detached and
  write their result to a Modal Volume.
- **Firecrawl.** Web search with page text for real object sizes: 575 searches, 6,269 credits. The pages feed the
  size ranges the checker uses. A reader keeps a size only when a verbatim quote from the page supports it, and
  converts units in code. The participant reviewed every range.
- **OpenAI.** Teacher answers, page reading and size estimates for candidate names: about 107 dollars by token
  count.
- **Hugging Face.** Jobs on one H200 each, in the stock Halo image, from the v3u run on: training of v3u, v5, v6a,
  v6b and v7 with their second seeds, generation of base Gemma's own answers for the training tasks, and live
  runs of the eval command. 24 jobs, about 49.8 dollars by job seconds, up to the v7 runs. Private repos hold a
  backup of each adapter and training set. Nothing is public yet.

## Limits

- Seed noise is large: two seeds of one recipe differ by up to 11 of 182 dev tasks. No gap between our tuned
  versions is outside it.
- The size ranges are reviewed estimates, not measurements.
- Every object is a box. Balls, lids and soft things are out of scope, and four thin names get no verdict from
  the controller stage.
- 59 of the 75 second-dev tasks are swapped sentences.
- The size vote is not bit-stable: its few-shot and second-adapter answers change a little with the batch layout
  (10 of 257 final answers in the live run). The plain adapter's answers did not change.
- The base model is gated on the Hub, and the eval command downloads MuJoCo at run time. The MuJoCo files come
  from our HuggingFace mirror first, then from PyPI and GitHub; if none answers, the command stops with an error.
