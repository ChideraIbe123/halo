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
- Branch of the public fork that holds the final code: submit

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Gemma 4 reads a robot task label from DROID and writes a strict JSON scene spec: one object and one target with
real-life sizes and positions. A fixed compiler builds a MuJoCo scene from the spec, and a staged checker verifies
it. We fine-tune Gemma with Halo SFT and attention LoRA on answers that pass every checker stage, and compare it
with base Gemma, a few-shot prompt, a lookup table and the teacher model. Nothing in `halo/` is changed; the
project code is under `scenespec/`. The judged entry is one LoRA adapter (training set v12 plus 6,000 multi-object rows, seed 0) run with the donor vote: the scene comes
from the adapter at full strength, and for object names with no scene row in training the object size is the
median of three size answers (the three fast donors): the same adapter at LoRA strength 0.5, base Gemma with a
few-shot prompt, and base Gemma's answer to a direct size question. No other model and no size reference is used.
With no adapter it does nothing. The full writeup is at
https://huggingface.co/spaces/Chidera123/writeup.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

Metric: percent of tasks whose single greedy answer passes checker stages 1 to 3. Headline: the sealed test set
(`scenespec/data/test_v0.jsonl`, 300 tasks, 229 scored, 71 unsupported: no size range on file), scored once, on
December 8, with the judged eval command (job t1, one H200 on Modal, seed 0): **34.5 for base Gemma (79 of 229),
84.7 for the entry (194 of 229)**. Conditions: one H200, bf16, thinking off, batch 8, at most 256 new tokens, MuJoCo
3.17.0. One measurement per side where the template asks for 3; greedy decoding does not depend on the seed.

- Test set, same run: the same adapter with the self-splice only 80.3 (184 of 229); the adapter alone 77.3 (177).
- Test set, same run, by group (56 seen object, 89 unseen object, 84 unseen pair): the entry passes 50, 69 and 75;
  base Gemma 18, 39 and 22.
- Dev, both dev sets pooled, 257 tasks, the official entry (adapter with `--donor_vote`): 29.2 for base Gemma (75 of
  257), 85.6 (220 of 257).
- Dev, 257 tasks, the same adapter with the self-splice only: 82.5. The same adapter alone: 77.0.
- Held-out set A, 210 tasks: 28.1 for base Gemma, 80.0 with the donor vote, 85.7 with the self-splice only, 81.4
  for the adapter alone.
- 1,000 generated items (seed 20261208): 15.6 for base Gemma, 69.0 with the donor vote, 70.2 with the self-splice
  only, 68.7 for the adapter alone; on the 500 unseen names 9.2 and 47.6. The earlier adapter (training set v12)
  with the same donor vote: 67.9.
- Multi-object extension (spec v1, its own checker, not scored by the judged eval command), second test, 300 items
  whose sentence templates are in no training row: 4.7 for base Gemma with a few-shot prompt, 51.7 for the adapter.
- Multi-object extension, first test (169 of 300 items share a template with a training row): 0.3 for base Gemma,
  2.0 with a few-shot prompt, 56.0 for the adapter; gpt-6.2-sol with the few-shot prompt 40.7, grok-4.7 28.0.

The donor vote was chosen by a rule logged before set A was scored, with an earlier adapter. The adapter was
changed twice by rules logged before their scores: to training set v12 (679 against 662 of 1,000 new items), then
to v12 plus the multi-object rows (set A 168 with 164 needed, 690 with 669 needed and 452 on seen names with 439
needed, the general-check bars, and a retrain from a clean copy at 223 on dev and 160 on the multi-object test).

## How to reproduce

```bash
# fine-tuning run (run.command, finetune.command): one GPU, H200, about 85 minutes; prints the adapter folder
python -m scenespec.train_plain --data scenespec/multi/data/sft_multi_v1.jsonl --tools_field tools --name run-m1 --out_dir /tmp/ckpt --report /tmp/ckpt/run-m1_train.json --epochs 2 --seed 0
# eval (finetune.eval_command): about 18 minutes with the adapter, about 5 for base Gemma (drop --adapter)
python -m scenespec.eval --data scenespec/data/test_v0.jsonl --sizes scenespec/data/sizes_v3_test_reviewed.json --frozen_test_ok --seed 0 --bootstrap_mujoco --adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote
# fresh items: generate with any seed, then score them with the eval's --data items.jsonl --sizes items_sizes.json
python -m scenespec.make_items --n 1000 --seed <seed> --out items.jsonl --sizes_out items_sizes.json
# multi-object extension (not the judged eval): generate items, write prompts, answer, score
python -m scenespec.multi.make_items --n 300 --seed <seed> --new_templates --out items.jsonl --sizes_out sizes.json
python -m scenespec.multi.score prompts --items items.jsonl --mode plain --out prompts.jsonl
python -m scenespec.infer_plain --prompts --tasks prompts.jsonl --adapter Chidera123/gemma4-26b-a4b-lora-main --max_new_tokens 512 --out answers.json
python -m scenespec.multi.score score --items items.jsonl --sizes sizes.json --answers answers.json --bootstrap_mujoco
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

The official model, its data and its eval depend on: google/gemma-4-26B-A4B-it (base model); DROID episode metadata
(task strings); MuJoCo 3.17.0 and MuJoCo Menagerie at commit 370c4396 (Franka Panda, Robotiq 2F-85); the LVIS v1,
THINGS, Open Images, WordNet 3.1 and Objects365 name lists; YCB published sizes (arXiv:1502.03143); public prompts
from tatsu-lab/alpaca, openai/gsm8k (train) and glaiveai/glaive-function-calling-v2 for the replay rows.
Experiments or pictures only: pi-star-0.6 (arXiv:2511.14759), MMLU, GSM8K (test), google/IFEval, Google Scanned
Objects, Objaverse 1.0 and nvidia/USDCraft-10K (arXiv:2610.11322). `builds_on` in the manifest has each entry.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

Every object is a box, and the size ranges the checker uses are reviewed estimates, not measurements. The size
table's ranges, used for generated fresh items, are agreed by two model labs and are not hand reviewed; the same
table supplies the sizes in the v12 training rows for other object names. On object
names seen in training a lookup table does as well as the tuned model. Two runs of one recipe with different seeds
differ by up to 11 of 182 dev tasks, so differences between our tuned versions are inside chance.
With no scene prompt the adapter stays near base Gemma: 817 against 820 of 1,000 MMLU questions, 290 against 293 of
300 GSM8K questions, 171 against 169 of 200 IFEval prompts, 164 against 166 of 200 tool-call prompts. There is one
seed of this recipe and one retrain of it. With this adapter the donor vote helps on dev (220 against 198 alone),
but the self-splice alone scores higher on set A (180 against 168) and on the generated items (702 against 690).
In the multi-object extension the adapter passes 104 of 150 items with training names only and 51 of 150 with a
held-out name on the second test; object sizes are its main failure. Both changes of the adapter were added after
earlier scores were seen. Answers depend slightly
on which tasks share a batch: 1 dev task changed between pass and fail between two batchings. The donor vote costs
about 2.6 times the GPU time of the adapter alone. Set A leans toward small food items, and its size ranges come from two model labs and a hand review.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ChideraIbe123, 2026-12-01
- Rules read and accepted by: @sumanthk123, 2026-12-07
