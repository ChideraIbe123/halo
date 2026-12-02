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
project code is under `scenespec/`. Results are not filled in yet: the frozen test set is scored once, at the
end. The draft of the full writeup, with dev numbers only, is `competition/WRITEUP_DRAFT.md`.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Every object is a box, and the size ranges the checker uses are reviewed estimates, not measurements. On object
names seen in training a lookup table does as well as the tuned model. One training run and one seed per version.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ChideraIbe123, 2026-12-01
