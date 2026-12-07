# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, firecrawl, nebius
- Team lead: @ChideraIbe123
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Gemma 4 reads a robot task label from DROID and writes a strict JSON scene spec: one object and one target with
real-life sizes and positions. A fixed compiler builds a MuJoCo scene from the spec, and a staged checker verifies
it. We fine-tune Gemma with Halo SFT and attention LoRA on answers that pass every checker stage, and compare it
with base Gemma, a few-shot prompt, a lookup table and the teacher model. Nothing in `halo/` is changed; the
project code is under `scenespec/`. The judged entry is one LoRA adapter (training set v12, seed 0) run with the donor vote: the scene comes
from the adapter at full strength, and for object names with no scene row in training the object size is the
median of three size answers (the three fast donors): the same adapter at LoRA strength 0.5, base Gemma with a
few-shot prompt, and base Gemma's answer to a direct size question. No other model and no size reference is used.
With no adapter it does nothing. The draft of the full writeup, with dev
numbers only, is `competition/WRITEUP_DRAFT.md`.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Draft, `final_review: false`. The headline is the frozen test set, which has not been scored yet: `result.baseline`
and `result.value` are empty. Metric: percent of tasks whose single greedy answer passes checker stages 1 to 3.
Conditions: one H200, bf16, thinking off, batch 8, seed 0; greedy decoding does not depend on the seed.

- Dev, both dev sets pooled, 257 tasks, the official entry (adapter with `--donor_vote`): 29.2 for base Gemma, 82.9.
- Dev, 257 tasks, the same adapter with the self-splice only: 79.0. The same adapter alone: 74.7.
- Held-out set A, 210 tasks: 28.1 for base Gemma, 79.0 with the donor vote, 80.5 with the self-splice only, 76.7
  for the adapter alone.
- 1,000 generated items (seed 20261206): 16.8 for base Gemma, 68.9 with the donor vote, 68.9 with the self-splice
  only, 69.0 for the adapter alone; on the 500 unseen names 9.6 and 48.2.
- 1,000 new generated items (seed 20261208), scored once to confirm the adapter: 15.6 for base Gemma, 67.9 with the
  donor vote, 68.6 for the adapter alone; on the 500 unseen names 9.2 and 47.0. The earlier adapter (training set
  v11) with the same donor vote: 66.2.

The donor vote was chosen by a rule logged before set A was scored, with the earlier adapter. The adapter was
changed from training set v11 to v12 by a rule logged before the new items were scored: 679 against 662 of 1,000,
with 15 more needed. The fourth donor (thinking answers, `--think_donor`) was dropped for run time.

## How to reproduce

```bash
# fine-tuning run (run.command): one GPU, H200, about 52 minutes; prints the adapter folder
python -m scenespec.train_plain --data scenespec/data/sft_v12.jsonl --tools_field tools --name run-v12s0 \
    --out_dir /tmp/ckpt --report /tmp/ckpt/run-v12s0_train.json --epochs 2 --seed 0
# eval (finetune.eval_command): about 18 minutes with the adapter
python -m scenespec.eval --data scenespec/data/test_v0.jsonl --sizes scenespec/data/sizes_v3_test_reviewed.json \
    --frozen_test_ok --seed 0 --bootstrap_mujoco --adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote
# fresh items: generate, then eval
python -m scenespec.make_items --n 300 --seed 1 --out items.jsonl --sizes_out items_sizes.json
python -m scenespec.eval --data items.jsonl --sizes items_sizes.json --seed 0 --bootstrap_mujoco \
    --adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

Eval interface: `--adapter` takes a Hub ID or a local folder; with no `--adapter` the base model is scored; `--seed`
sets the seed; each system prints one JSON line (adapter alone, self-splice, donor vote) and the last line printed
is the judged score. The generator needs no network and no model; a new seed gives new items, and
`--sentence "put the stapler in the box"` writes one hand-written task. A size range comes from the reviewed
files first and from `scenespec/data/size_table_v1.json` second; a task whose object or target has no range is
named in a printed line and counted as unsupported. The eval takes about 4.5 minutes per
100 generated items with half unseen names, plus about 1 minute to load. `--think_donor` adds a fourth, slower donor; it is off by default and not the judged entry.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Every object is a box, and the size ranges the checker uses are reviewed estimates, not measurements. The size
table's ranges, used for generated fresh items, are agreed by two model labs and are not hand reviewed; the same
table supplies the sizes in the v12 training rows for other object names. On object
names seen in training a lookup table does as well as the tuned model. Two runs of one recipe with different seeds
differ by up to 11 of 182 dev tasks, so differences between our tuned versions are inside chance.
With no scene prompt the adapter stays near base Gemma: 816 against 820 of 1,000 MMLU questions, 293 against 293 of
300 GSM8K questions, 170 against 169 of 200 IFEval prompts, 166 against 166 of 200 tool-call prompts. The v12
adapter was not a named candidate of its own experiment; its confirmation on new items was added after those
scores were seen, and the new items share their 229 unseen object names with the earlier generated items. With
this adapter the donor vote helps on dev (213 against 192 alone) but not on generated items (689 against 690, and
679 against 686), and on set A the self-splice alone scores 169 against 166 for the vote. Answers depend slightly
on which tasks share a batch: 1 dev task changed between pass and fail between two batchings. The donor vote costs
about 2.6 times the GPU time of the adapter alone. Set A leans toward small food items, and its size ranges come from two model labs and a hand review.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ChideraIbe123, 2026-12-01
