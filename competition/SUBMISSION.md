# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, firecrawl
- Team lead: @ChideraIbe123
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Gemma 4 reads a robot task label from DROID and writes a strict JSON scene spec: one object and one target with
real-life sizes and positions. A fixed compiler builds a MuJoCo scene from the spec, and a staged checker verifies
it. We fine-tune Gemma with Halo SFT and attention LoRA on answers that pass every checker stage, and compare it
with base Gemma, a few-shot prompt, a lookup table and the teacher model. Nothing in `halo/` is changed; the
project code is under `scenespec/`. The judged entry is one LoRA adapter (training set v11, seed 0) run with the donor vote: the scene comes
from the adapter at full strength, and for object names that are not in the training list the object size is the
median of four size answers: the same adapter at LoRA strength 0.5, base Gemma with a few-shot prompt, and base
Gemma's answers to a direct size question with thinking off and on. No other model and no size reference is used.
With no adapter it does nothing. The draft of the full writeup, with dev
numbers only, is `competition/WRITEUP_DRAFT.md`.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Draft, `final_review: false`. The headline is the frozen test set, which has not been scored yet: `result.baseline`
and `result.value` are empty. Metric: percent of tasks whose single greedy answer passes checker stages 1 to 3.
Conditions: one H200, bf16, thinking off, batch 8, seed 0; greedy decoding does not depend on the seed.

- Dev, both dev sets pooled, 257 tasks, the official entry (adapter with `--donor_vote`): 29.2 for base Gemma, 82.9.
- Dev, 257 tasks, the same adapter with the self-splice only: 79.0. The same adapter alone: 75.5.
- Held-out set A, 210 tasks, scored once to choose the method: 28.1 for base Gemma, 74.8 with the donor vote,
  70.0 with the self-splice only, 70.0 for the adapter alone.

The donor vote was chosen by a rule logged before set A was scored: 157 of 210 tasks against 147, with 5 needed.

## How to reproduce

```bash
python -m scenespec.eval --data scenespec/data/test_v0.jsonl --sizes scenespec/data/sizes_v3_test_reviewed.json \
    --frozen_test_ok --seed 0 --bootstrap_mujoco --adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

One GPU, measured on H200, about 39 minutes. It prints the score of the adapter alone first, then the self-splice,
and the donor vote last; the last line is the judged score. Without `--adapter` the same command scores base Gemma. The command
cannot run at `base_commit`, where `scenespec/` does not exist.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Every object is a box, and the size ranges the checker uses are reviewed estimates, not measurements. On object
names seen in training a lookup table does as well as the tuned model. Two runs of one recipe with different seeds
differ by up to 11 of 182 dev tasks, so differences between our tuned versions are inside chance.
With no scene prompt the adapter stays near base Gemma: 813 against 820 of 1,000 MMLU questions, 293 against 293 of
300 GSM8K questions, 167 against 169 of 200 IFEval prompts, 168 against 166 of 200 tool-call prompts. A second seed
was 1.3 points under base on GSM8K. On set A the second seed scores 126 of 210 alone against 147, and the
self-splice alone adds nothing (147 and 147). Answers depend slightly on which tasks share a batch: 1 dev task
changed between pass and fail between two batchings. The donor vote costs about 3.7 times the GPU time of the
adapter alone. Set A leans toward small food items, and its size ranges come from two model labs and a hand review.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ChideraIbe123, 2026-12-01
