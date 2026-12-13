---
base_model: google/gemma-4-26B-A4B-it
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
tags: [lora, halo, white-circle-halo-competition, robotics, mujoco, scene-generation]
datasets: [Chidera123/gemma4-lora-main-files]
license: apache-2.0
---

# Gemma 4 26B-A4B LoRA adapter: checked robot scenes from task sentences

It turns one robot task sentence, such as "put the blue pen in the bowl", into a JSON scene spec that a fixed
compiler builds in MuJoCo and a staged checker verifies.

**This model was made for the White Circle Halo competition (track `ft-gemma`) and was trained with Halo 1.3.0** (Halo SFT
with LoRA on the attention projections).

Team lead: @ChideraIbe123

[Video](https://youtu.be/kJhezc3-rQQ) · [Demo](https://huggingface.co/spaces/Chidera123/demo) ·
[Code](https://github.com/ChideraIbe123/halo) · [Writeup](https://huggingface.co/spaces/Chidera123/writeup)

Platforms used: Halo, Modal, Hugging Face, Firecrawl, Nebius Token Factory, OpenAI and xAI.

## Results

Measure: the share of tasks whose single greedy answer passes checker stages 1 to 3 (valid JSON within bounds;
geometry and real-life size ranges; the scene compiles and settles in MuJoCo 3.17.0). The judged score is the last
line the eval command prints (the donor vote).

**Sealed test set (scored once, 2026-12-08, eval seed 0): 194 of 229, 84.7% (95% interval 79.5 to 88.8), against
79 of 229, 34.5% (28.6 to 40.9) for base Gemma.**

| Test set, scored tasks | Base Gemma | Adapter alone | Self-splice | Entry (donor vote, judged) |
|---|---|---|---|---|
| All, 229 | 79 (34.5%) | 177 (77.3%) | 184 (80.3%) | **194 (84.7%)** |
| Seen object, 56 | 18 | 50 | 49 | 50 |
| Unseen object, 89 | 39 | 52 | 60 | 69 |
| Unseen object and target pair, 84 | 22 | 75 | 75 | 75 |

The test set has 300 tasks: 71 of them are not scored because no size range is on file for the object or the
target, so 229 are scored.

| Other sets (eval seed 0) | Tasks | Base Gemma | Entry (donor vote) | Adapter alone | Self-splice |
|---|---|---|---|---|---|
| Dev (dev_v0 + dev2_v0) | 257 | 75 (29.2%) | 220 (85.6%) | 198 (77.0%) | 212 (82.5%) |
| Held-out set A: 70 object names in no training row | 210 | 59 (28.1%) | 168 (80.0%) | 171 (81.4%) | 180 (85.7%) |
| Generated tasks, generator seed 20261208 | 1,000 | 156 (15.6%) | 690 (69.0%) | 687 (68.7%) | 702 (70.2%) |

Multi-object extension (spec version 1, 2 to 4 boxes in a scene; checker v1 stages 1 to 3; not scored by the judged
eval command), 300 tasks a test:

| Test | Base Gemma, plain prompt | Base Gemma, few-shot | Adapter |
|---|---|---|---|
| Second test: sentence templates in no training row (seed 20261212) | | 14 (4.7%) | 155 (51.7%) |
| First test: the training rows' grammar (seed 20261209) | 1 (0.3%) | 6 (2.0%) | 168 (56.0%) |

General ability with no scene prompt, adapter against base Gemma (exact match): MMLU 817 against 820 of 1,000; GSM8K
(test split) 290 against 293 of 300; IFEval 171 against 169 of 200; tool calls (glaive) 164 against 166 of 200.

### Against frontier models

The same 1,000 generated tasks (generator seed 20261208): 500 with object names from training and 500 with 229
object names held out of every training row. The frontier rows use a few-shot prompt (few-shot v1) through their
providers' APIs.

| System | Passed of 1,000 | Seen names, of 500 | Unseen names, of 500 | API dollars | Multi-object second test, of 300 |
|---|---|---|---|---|---|
| Base Gemma, plain prompt | 156 | 110 | 46 | n/a (own GPU) | 14 (few-shot) |
| **This adapter, donor vote (the entry)** | **690** | **452** | 238 | n/a (own GPU) | **155** |
| `openai: gpt-6.2-sol`, few-shot | 677 | 411 | **266** | 9.71 | 119 |
| `xai: grok-4.7`, few-shot (first answer per task) | 567 | 346 | 221 | 12.68 | 78 |

On names seen in training the entry passes more tasks than both frontier models; on unseen names gpt-6.2-sol passes
more (266 against 238).

## How to use

The adapter loads on top of the base model with PEFT. The prompt is the eval command's own prompt, built by
`scenespec.prompt.build_prompt` from the [code](https://github.com/ChideraIbe123/halo) (folder `scenespec/`); run
from the root of that repo.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from scenespec.prompt import build_prompt

base, revision = "google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
tokenizer = AutoTokenizer.from_pretrained(base, revision=revision)
model = AutoModelForImageTextToText.from_pretrained(base, revision=revision, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
model = PeftModel.from_pretrained(model, "Chidera123/gemma4-26b-a4b-lora-main").eval()

sentence = "put the blue pen in the bowl"
contract = {"object": "blue pen", "target": "bowl", "relation": "in"}          # fixed by the task, outside the model's answer
chat = [{"role": "user", "content": build_prompt(sentence, contract)}]
encoded = tokenizer.apply_chat_template([chat], add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
rows = model.generate(**encoded, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(rows[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

The answer this adapter gave for that dev task (`dev_v0_0084`, an object and target pair in no training row), from
the saved outputs of the eval run (`scenespec/results/modal/m_m1_dev.json`), not a new run:

```json
{"version": 0, "object": {"shape": "box", "size_m": [0.145, 0.012, 0.012], "xy_m": [0.42, -0.16], "yaw_rad": 0.0}, "target": {"kind": "container", "footprint": "round", "half_m": 0.1, "height_m": 0.06, "xy_m": [0.58, 0.12]}}
```

Units are metres and radians: a 14.5 cm pen lying 16 cm to the right of centre, and a round bowl 20 cm across and
6 cm tall. To build the MuJoCo model and check the answer with the repo's compiler and checker (it passes stages 1
to 3):

```python
build_scene(parse_spec(answer), menagerie); check_output(answer, Contract("blue pen", "bowl", "in", "pen", "bowl"), sizes, sim=lambda s, r: check_sim(s, r, menagerie))
```

(`build_scene` from `scenespec.compile`, `parse_spec` from `scenespec.spec`, `check_output` from `scenespec.checker`,
`Contract` from `scenespec.geometry`, `check_sim` from `scenespec.simcheck`; `menagerie` is the folder from
`scenespec.bootstrap.bootstrap_menagerie`, `sizes` is `scenespec/data/sizes_v3_reviewed.json` read as JSON.)

## What is in this repo

- The judged adapter is at the root (training set v12 plus 6,000 multi-object rows, seed 0, revision 3e13a23c).
- `v12`, `v11` and `v3u` hold earlier adapters. `aux` holds the second adapter of the eval command's `--vote`
  option. None of them is used by the judged command.

## How it was made

| | |
|---|---|
| Method | Halo SFT, LoRA r 64, alpha 128, on `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Recipe | `scenespec/configs/gemma4-26b-a4b-sft-lora.yaml` |
| Command | `python -m scenespec.train_plain --data scenespec/multi/data/sft_multi_v1.jsonl --tools_field tools --name run-m1 --out_dir /tmp/ckpt --report /tmp/ckpt/run-m1_train.json --epochs 2 --seed 0` |
| Training set | 26,679 rows: set v12 (20,679 rows: 13,230 scene rows, 5,186 size rows, 2,263 replay rows) and 6,000 multi-object rows (3,000 clutter tasks, 3,000 two-object tasks) |
| Settings | 2 epochs, batch 4, learning rate 1e-4 cosine, 20 warmup steps, max length 1,024, bf16, seed 0 |
| Hardware and time | one H200, 5,071.9 s (about 85 min) |

- **Training scene rows include outputs from `openai: gpt-6.2-sol`.** Scene answers were written by gpt-6.2-sol,
  by base Gemma with a few-shot prompt and by our earlier adapters; an answer is kept only if it passes every
  checker stage it can be judged on.
- Replay rows: public prompts (alpaca, GSM8K train split, glaive-function-calling-v2) with base Gemma's own answers,
  so that general ability stays near the base model.
- A retrain from a clean copy scores 223 of 257 on dev (donor vote) and 160 of 300 on the multi-object second test.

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
  base Gemma with a few-shot prompt, and base Gemma's answer to a direct size question. No other model and no size
  reference is used.

## Limits

- Every object is a box. The size ranges the checker uses are reviewed estimates, not measurements.
- On object names seen in training a lookup table does as well as the tuned model.
- Two runs of one recipe with different seeds differ by up to 11 of 182 dev tasks. There is one seed of this recipe
  and one retrain of it, which scores 223 against 220 on dev.
- With this adapter the donor vote helps on dev (220 against 198 alone), but the self-splice alone scores higher on
  set A (180 against 168) and on the generated tasks (702 against 690).
- On generated tasks with new object names it passes 238 of 500, against 452 of 500 on training names.
- Multi-object extension: 104 of 150 tasks with training names only and 51 of 150 with a held-out name on the
  second test; object sizes are the main failure.
- The sizes in the v12 training rows come from the size table that also supplies the ranges of generated tasks (for
  other object names); the table is agreed by two model labs and is not hand reviewed.
- The donor vote costs about 2.6 times the GPU time of the adapter alone on dev (about 860 s against about 330 s).
- Answers depend slightly on which tasks share a batch: 1 dev task changed between pass and fail between two
  batchings.
- Set A leans toward small food items; its size ranges come from two model labs and a hand review.

## Training data terms

The adapter weights are released under Apache 2.0, the license of the base model. The training data includes
sources with non-commercial terms (`tatsu-lab/alpaca`, CC BY-NC 4.0) and academic-use terms (the Objects365 and
THINGS name lists), and outputs of OpenAI models (gpt-6.2-sol, gpt-6.2-astra) and xAI models (grok-4.7), which are
subject to those providers' terms. Check those terms before any commercial use. Every source, its license and a link
are listed on the dataset card:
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
| Web pages read through Firecrawl | size evidence for the checker's ranges; only reviewed ranges are stored, with source links | per site |
| MuJoCo 3.17.0 | checker stage 3 | Apache 2.0 |
| MuJoCo Menagerie at commit 370c4396 | Franka Panda (Apache 2.0), Robotiq 2F-85 (BSD-2-Clause) | as listed |

Code: [github.com/ChideraIbe123/halo](https://github.com/ChideraIbe123/halo), folder `scenespec/`.
