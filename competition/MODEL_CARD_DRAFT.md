---
# Draft. Not published. The participant reads it first.
base_model: google/gemma-4-26B-A4B-it
library_name: peft
pipeline_tag: text-generation
tags: [lora, halo, white-circle-halo-competition, robotics, mujoco, scene-generation]
datasets: [Chidera123/gemma4-lora-main-files]
# license: to set by the participant (the adapter follows the base model's terms; to check)
---

# Gemma 4 26B-A4B LoRA adapter: simulator scene specs from robot task labels

**This model was made for the White Circle Halo competition (track `ft-gemma`) and was trained with Halo**
(Halo SFT with LoRA on the attention projections). Writeup: ______ (link to add).

## What it is

- A LoRA adapter for `google/gemma-4-26B-A4B-it` (revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`).
- Input: one robot task sentence in the style of the DROID dataset, for example "put the marker in the cup".
- Output: one strict JSON scene spec (version 0): one object (a box with a real-life size, a position and a yaw)
  and one target (a container or a surface with a size and a position).
- A fixed compiler builds a MuJoCo scene from the spec and a staged checker verifies it: stage 1 strict JSON and
  bounds, stage 2 geometry and real-life size ranges, stage 3 the scene compiles and settles in MuJoCo 3.17.0.
- The judged adapter is at the root of the repo (training set v12, seed 0). The folders `v11` and `v3u` hold
  earlier adapters that are not used.

## How it was made

| | |
|---|---|
| Method | Halo SFT, LoRA r 64, alpha 128, on `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Recipe | `scenespec/configs/gemma4-26b-a4b-sft-lora.yaml` |
| Command | `python -m scenespec.train_plain --data scenespec/data/sft_v12.jsonl --tools_field tools --name run-v12s0 --out_dir /tmp/ckpt --report /tmp/ckpt/run-v12s0_train.json --epochs 2 --seed 0` |
| Training set | v12: 20,679 rows: 13,230 scene rows (7,767 of v11 and 5,463 for 2,788 further names), 5,186 size rows and 2,263 replay rows |
| Settings | 2 epochs, batch 4, learning rate 1e-4 cosine, 20 warmup steps, max length 1,024, bf16, seed 0 |
| Hardware and time | one H200, 3,116 s |

- Scene rows: answers that pass every checker stage they can be judged on, written by `openai: gpt-6.2-sol`, by
  base Gemma with a few-shot prompt and by our earlier adapters.
- Replay rows: public prompts (alpaca, GSM8K train split, glaive-function-calling-v2) with base Gemma's own
  answers, so that general ability stays near the base model.

## How to run the eval

```bash
python -m scenespec.eval --data scenespec/data/test_v0.jsonl --sizes scenespec/data/sizes_v3_test_reviewed.json \
    --frozen_test_ok --seed 0 --bootstrap_mujoco --adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote
```

- `--adapter` takes a Hub ID or a local folder. Without `--adapter` the command scores the base model.
- `--seed` sets the seed. Decoding is greedy and does not depend on it.
- Fresh items: `python -m scenespec.make_items --n 1000 --seed <seed> --out items.jsonl --sizes_out items_sizes.json`
  writes new tasks with no network and no model; score them with `--data items.jsonl --sizes items_sizes.json`.
- With an adapter the command prints the adapter alone, then the self-splice, then the donor vote. **The last
  printed line is the judged score.**
- Donor vote: the scene comes from the adapter at full strength. Only for object names that are not in the
  training list, the object size is the per-rank median of three size answers: the adapter at LoRA strength 0.5,
  base Gemma with a few-shot prompt, and base Gemma's answer to a direct size question.
  No other model and no size reference is used.

## Results (percent of tasks whose single greedy answer passes checker stages 1 to 3)

| Set | Base Gemma | Adapter alone | Self-splice | Donor vote (judged) |
|---|---|---|---|---|
| Dev, both dev sets pooled, 257 tasks, from the eval command | 29.2 | 74.7 | 79.0 | 82.9 |
| Held-out set A, 210 tasks, 70 object names in no training set | 28.1 | 76.7 | 80.5 | 79.0 |
| 1,000 generated items, seed 20261206 | 16.8 | 69.0 | 68.9 | 68.9 |
| 1,000 new generated items, seed 20261208 | 15.6 | 68.6 | 67.6 | 67.9 |

The frozen test set has not been scored yet.

General ability with no scene prompt, adapter against base: MMLU 816 against 820 of 1,000, GSM8K 293 against 293
of 300, IFEval 170 against 169 of 200, tool-call prompts 166 against 166 of 200.

## Limits

- Every object is a box. The size ranges the checker uses are reviewed estimates, not measurements.
- On object names seen in training a lookup table does as well as the tuned model.
- Two runs of one recipe with different seeds differ by up to 11 of 182 dev tasks. With the donor vote a second seed
  scores 220 against 213 on dev, 165 against 166 on set A and 675 against 689 on the seed 20261206 items.
- With this adapter the donor vote helps on dev but not on generated items (689 against 690 for the adapter alone,
  679 against 686), and on set A the self-splice alone scores 169 against 166 for the vote.
- The sizes in the v12 training rows come from the size table that also supplies the ranges of generated items
  (for other object names); the table is agreed by two model labs and is not hand reviewed.
- The donor vote costs about 2.6 times the GPU time of the adapter alone on dev.
- On generated items with new object names it passes 241 of 500, against 448 of 500 on training names.
- Answers depend slightly on which tasks share a batch: 1 dev task changed between pass and fail between two
  batchings.
- Set A leans toward small food items; its size ranges come from two model labs and a hand review.

## Sources and licenses

| Source | Use | License |
|---|---|---|
| `google/gemma-4-26B-A4B-it` | base model | to check (the base model's terms) |
| DROID robot dataset, episode metadata | task sentences | to check (believed CC BY 4.0, not verified) |
| LVIS v1 category list | object names | CC BY 4.0 |
| YCB object and model set, arXiv:1502.03143, Table II | published sizes for size ranges | to check |
| THINGS concept list, Open Images boxable classes, Objects365 categories, WordNet 3.1 | object names of the size table | to check |
| `openai: gpt-6.2-astra`, `xai: grok-4.7` | size ranges of the size table | model output; terms to check |
| `tatsu-lab/alpaca` | replay prompts | CC BY-NC 4.0 by its dataset card (to confirm) |
| `openai/gsm8k`, train split | replay prompts | MIT |
| `glaiveai/glaive-function-calling-v2` | replay prompts | Apache-2.0 by its dataset card (to confirm) |
| MuJoCo 3.17.0 | checker stage 3 | Apache-2.0 |
| MuJoCo Menagerie at commit 370c4396 | Franka Panda (Apache-2.0), Robotiq 2F-85 (BSD-2-Clause) | as listed |

Code: branch of the public Halo fork named in `competition/SUBMISSION.md`, folder `scenespec/`.
Team lead: @ChideraIbe123.
