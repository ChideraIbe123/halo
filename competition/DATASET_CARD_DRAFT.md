---
# Draft. Not published. The participant reads it first.
language: [en]
task_categories: [text-generation]
tags: [halo, white-circle-halo-competition, robotics, mujoco, scene-generation]
size_categories: [1K<n<10K]
license: other
license_name: mixed (each source keeps its own license; see "Sources and licenses")
---

# Training files for the scene spec adapter (set v12 plus multi-object rows)

**This dataset was made for the White Circle Halo competition (track `ft-gemma`). The model trained on it,
`Chidera123/gemma4-26b-a4b-lora-main`, was trained with Halo.** Writeup: ______ (link to add).

## What it is

- `scenespec/multi/data/sft_multi_v1.jsonl`: 26,679 rows, the training set of the judged adapter: every row of
  `sft_v12.jsonl` plus 6,000 multi-object rows (3,000 clutter tasks and 3,000 two object tasks, spec version 1),
  built with no model by `scenespec/multi/build_rows.py`: verified single object scenes combined, the added objects
  placed by trial, kept only if the multi-object checker passes stages 1 to 3. sha256
  `59f5e51e74e17d1c499dd063e97646204c0b3be82b9e57352a41852fd112f386`.
- `sft_v12.jsonl`: 20,679 rows of `{"prompt": [user, assistant]}`; replay rows with a tool call carry their tool
  declarations in `tools`. sha256 `922b2db8f64b98dbb7bd338dad23f51984182e6cfc1fa5a9cd20bfeabc0c8b29`. It holds
  every row of the earlier set `sft_v11.jsonl` (8,729 rows), which is also in this repo.
- 7,767 scene rows: a robot task sentence and a strict JSON scene spec (one box object and one target with
  real-life sizes and positions) that passes every checker stage it can be judged on.
- 5,463 more scene rows for 2,788 further object names: a training row with the name swapped in and a size inside
  the name's range in the size table, kept only if the checker passes.
- 5,186 size rows: a direct size question for one object name, answered with the typical size of the size table.
- 2,263 replay rows: 750 tool-call, 750 math, 450 format and 313 instruction prompts with base Gemma's own answers.

## How it was made

- Code: `scenespec/build_training_set_v12.py`, on top of `scenespec/build_training_set_v11.py` (whose scene rows
  are those of the earlier set v3u, built by `scenespec/build_training_set_v3.py`).
- Size table: `scenespec/data/size_table_v1.json` (`scenespec/tasks/build_size_table.py`): 7,775 object names from
  LVIS, THINGS, Open Images, Objects365, DROID task strings and WordNet, with size ranges that `openai:
  gpt-6.2-astra` and `xai: grok-4.7` agree on; not hand reviewed. 2,589 names are held out of every row
  (`scenespec/data/names_v12_split.json`); the other 5,186 are the training part.
- Task sentences: real DROID task strings, and sentences made by swapping a new object name into a real DROID
  training sentence (marked `synthetic` in the verified file).
- Object names: DROID task strings, LVIS categories and the YCB object table; 146 names in the first training list
  (`scenespec/data/train_names_v3u.json`); 2,934 names have a scene row in v12 (`scenespec/data/train_names_v12.json`).
- Scene answers were proposed by `openai: gpt-6.2-sol`, by `google/gemma-4-26B-A4B-it` with a few-shot prompt and
  by that model with our earlier LoRA adapters (run on Modal and Hugging Face). An answer is kept only if the
  checker passes it: strict JSON and bounds, geometry and size ranges, and the MuJoCo stages.
- Size ranges the checker uses for training names: web evidence gathered with Firecrawl, reviewed by the
  participant. They are reviewed estimates, not measurements.
- Replay rows: public prompts from `tatsu-lab/alpaca`, `openai/gsm8k` (train split) and
  `glaiveai/glaive-function-calling-v2`, answered by base Gemma with at most 512 new tokens; 437 answers cut at
  the token limit were dropped.
- Overlap with the eval sets (exact sentences, near duplicates, shared object names): see the contamination
  table `scenespec/results/contamination_v2.json` (`scenespec/analysis/contamination.py`): no eval sentence equals a
  training sentence in any set.

## Limits

- Every object is a box. A target is at most 0.30 m across and an object at most 0.30 m long.
- The size ranges are reviewed estimates, not measurements.
- 2,558 of the 7,767 scene rows use sentences made by swapping a name into a real sentence.

## Sources and licenses

The dataset has no single license: each part keeps the license of its source. Rows built from `tatsu-lab/alpaca`
prompts are CC BY-NC 4.0 (non-commercial). Names from Objects365 and THINGS are for academic use. Answers and size
ranges written by OpenAI and xAI models are subject to those providers' terms. Check these before any commercial
use.

| Source | Use | License | Link |
|---|---|---|---|
| DROID robot dataset, episode metadata | task sentences | CC BY 4.0 | https://droid-dataset.github.io/ |
| LVIS v1 category list | object names | CC BY 4.0 | https://www.lvisdataset.org/ |
| YCB object and model set, arXiv:1502.03143, Table II | object names and published sizes | CC BY 4.0 | https://registry.opendata.aws/ycb-benchmarks |
| Open Images V7 boxable classes | object names of the size table | CC BY 4.0 (annotations) | https://storage.googleapis.com/openimages/web/factsfigures_v7.html |
| WordNet 3.1 | object names and definitions of the size table | WordNet license | https://wordnet.princeton.edu/license-and-commercial-use |
| Objects365 categories | object names of the size table | CC BY 4.0 annotations; academic use only | https://www.objects365.org/download.html |
| THINGS concept list | object names of the size table | academic use | https://osf.io/jum2f/ |
| `tatsu-lab/alpaca` | replay prompts | **CC BY-NC 4.0 (non-commercial)**; these rows carry it | https://huggingface.co/datasets/tatsu-lab/alpaca |
| `openai/gsm8k`, train split | replay prompts | MIT | https://huggingface.co/datasets/openai/gsm8k |
| `glaiveai/glaive-function-calling-v2` | replay prompts | Apache 2.0 | https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2 |
| `google/gemma-4-26B-A4B-it` | wrote scene answers and all replay answers | Apache 2.0 | https://ai.google.dev/gemma/docs/gemma_4_license |
| `openai: gpt-6.2-sol`, `openai: gpt-6.2-astra` | scene answers; size ranges of the size table | model output, subject to OpenAI's terms | https://openai.com/policies/services-agreement/ |
| `xai: grok-4.7` | size ranges of the size table | model output, subject to xAI's terms | https://x.ai/legal/terms-of-service-enterprise |
| MuJoCo Menagerie at commit 370c4396 | Franka Panda (Apache 2.0) and Robotiq 2F-85 (BSD-2-Clause) models for the checker | Apache 2.0 / BSD-2-Clause | https://github.com/google-deepmind/mujoco_menagerie |
| Web pages read through Firecrawl | size evidence; only reviewed ranges are stored, with source links | per site | the source link of each range |

Team lead: @ChideraIbe123.
