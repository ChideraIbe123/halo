---
# Draft. Not published. The participant reads it first.
base_model: google/gemma-4-26B-A4B-it
library_name: peft
pipeline_tag: text-generation
tags: [lora, halo, white-circle-halo-competition, robotics, mujoco, scene-generation]
datasets: [Chidera123/gemma4-lora-main-files]
license: apache-2.0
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
- The judged adapter is at the root of the repo (training set v12 plus 6,000 multi-object rows, seed 0). The
  folders `v12`, `v11` and `v3u` hold earlier adapters that are not used.
- Second output format, an extension that the judged eval does not score: spec version 1, a scene with 2 to 4
  named boxes, one target and the names of the one or two objects to move (`scenespec/multi/`).

## How it was made

| | |
|---|---|
| Method | Halo SFT, LoRA r 64, alpha 128, on `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Recipe | `scenespec/configs/gemma4-26b-a4b-sft-lora.yaml` |
| Command | `python -m scenespec.train_plain --data scenespec/multi/data/sft_multi_v1.jsonl --tools_field tools --name run-m1 --out_dir /tmp/ckpt --report /tmp/ckpt/run-m1_train.json --epochs 2 --seed 0` |
| Training set | 26,679 rows: set v12 (13,230 scene rows, 5,186 size rows, 2,263 replay rows) and 6,000 multi-object rows (3,000 clutter tasks, 3,000 two object tasks) |
| Settings | 2 epochs, batch 4, learning rate 1e-4 cosine, 20 warmup steps, max length 1,024, bf16, seed 0 |
| Hardware and time | one H200, 5,072 s |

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
| Dev, both dev sets pooled, 257 tasks, from the eval command | 29.2 | 77.0 | 82.5 | 85.6 |
| Held-out set A, 210 tasks, 70 object names in no training set | 28.1 | 81.4 | 85.7 | 80.0 |
| 1,000 generated items, seed 20261208 | 15.6 | 68.7 | 70.2 | 69.0 |

Multi-object extension (spec v1, checker v1 stages 1 to 3, 300 items a test; not the judged eval):

| Test | Base Gemma, plain | Base Gemma, few-shot | Adapter, plain prompt |
|---|---|---|---|
| Second test: sentence templates in no training row | | 4.7 | 51.7 |
| First test: the training rows' grammar | 0.3 | 2.0 | 56.0 |

The frozen test set has not been scored yet.

General ability with no scene prompt, adapter against base: MMLU 817 against 820 of 1,000, GSM8K 290 against 293
of 300, IFEval 171 against 169 of 200, tool-call prompts 164 against 166 of 200.

## Limits

- Every object is a box. The size ranges the checker uses are reviewed estimates, not measurements.
- On object names seen in training a lookup table does as well as the tuned model.
- Two runs of one recipe with different seeds differ by up to 11 of 182 dev tasks. There is one seed of this
  recipe and one retrain of it, which scores 223 against 220 on dev.
- With this adapter the donor vote helps on dev (220 against 198 alone), but the self-splice alone scores higher on
  set A (180 against 168) and on the generated items (702 against 690).
- Multi-object extension: 104 of 150 items with training names only and 51 of 150 with a held-out name on the
  second test; object sizes are the main failure.
- The sizes in the v12 training rows come from the size table that also supplies the ranges of generated items
  (for other object names); the table is agreed by two model labs and is not hand reviewed.
- The donor vote costs about 2.6 times the GPU time of the adapter alone on dev.
- On generated items with new object names it passes 238 of 500, against 452 of 500 on training names.
- Answers depend slightly on which tasks share a batch: 1 dev task changed between pass and fail between two
  batchings.
- Set A leans toward small food items; its size ranges come from two model labs and a hand review.

## Training data terms

The adapter weights are released under Apache 2.0, the license of the base model. The training data includes
sources with non-commercial terms (`tatsu-lab/alpaca`, CC BY-NC 4.0) and academic-use terms (the Objects365 and
THINGS name lists), and outputs of OpenAI models (gpt-6.2-sol, gpt-6.2-astra) and xAI models (grok-4.7), which
are subject to those providers' terms. Check those terms before any commercial use. Every source, its license and
a link are listed on the dataset card:
[Chidera123/gemma4-lora-main-files](https://huggingface.co/datasets/Chidera123/gemma4-lora-main-files).

## Sources and licenses

| Source | Use | License |
|---|---|---|
| `google/gemma-4-26B-A4B-it` | base model | Apache 2.0 |
| DROID robot dataset, episode metadata | task sentences | CC BY 4.0 |
| LVIS v1 category list | object names | CC BY 4.0 |
| YCB object and model set, arXiv:1502.03143, Table II | published sizes for size ranges | CC BY 4.0 |
| Open Images boxable classes | object names of the size table | CC BY 4.0 |
| WordNet 3.1 | object names of the size table | WordNet license |
| Objects365 categories, THINGS concept list | object names of the size table | academic use |
| `openai: gpt-6.2-sol`, `openai: gpt-6.2-astra`, `xai: grok-4.7` | scene answers, size ranges of the size table | model output, subject to OpenAI's and xAI's terms |
| `tatsu-lab/alpaca` | replay prompts | CC BY-NC 4.0 (non-commercial) |
| `openai/gsm8k`, train split | replay prompts | MIT |
| `glaiveai/glaive-function-calling-v2` | replay prompts | Apache 2.0 |
| MuJoCo 3.17.0 | checker stage 3 | Apache-2.0 |
| MuJoCo Menagerie at commit 370c4396 | Franka Panda (Apache-2.0), Robotiq 2F-85 (BSD-2-Clause) | as listed |

Code: branch of the public Halo fork named in `competition/SUBMISSION.md`, folder `scenespec/`.
Team lead: @ChideraIbe123.
