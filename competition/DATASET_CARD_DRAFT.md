---
# Draft. Not published. The participant reads it first.
language: [en]
task_categories: [text-generation]
tags: [halo, white-circle-halo-competition, robotics, mujoco, scene-generation]
size_categories: [1K<n<10K]
# license: to set by the participant (the parts carry different licenses, see the table; to check)
---

# Training files for the scene spec adapter (set v11)

**This dataset was made for the White Circle Halo competition (track `ft-gemma`). The model trained on it,
`Chidera123/gemma4-26b-a4b-lora-main`, was trained with Halo.** Writeup: ______ (link to add).

## What it is

- `sft_v11.jsonl`: 8,729 rows of `{"prompt": [user, assistant]}`; replay rows with a tool call carry their tool
  declarations in `tools`. sha256 `1cf953fbb89c82db615c5cc1891fb4f7c1a397fa2cc6b0ae4961b0eef4f6c214`.
- 7,767 scene rows: a robot task sentence and a strict JSON scene spec (one box object and one target with
  real-life sizes and positions) that passes every checker stage it can be judged on.
- 962 replay rows: 300 tool-call, 300 math, 185 format and 177 instruction prompts with base Gemma's own answers.

## How it was made

- Code: `scenespec/build_training_set_v11.py` (the scene rows are those of the earlier set v3u, built by
  `scenespec/build_training_set_v3.py`).
- Task sentences: real DROID task strings, and sentences made by swapping a new object name into a real DROID
  training sentence (marked `synthetic` in the verified file).
- Object names: DROID task strings, LVIS categories and the YCB object table; 146 names in the training list
  (`scenespec/data/train_names_v3u.json`).
- Scene answers were proposed by `openai: gpt-6.2-sol`, by `google/gemma-4-26B-A4B-it` with a few-shot prompt and
  by that model with our earlier LoRA adapters (run on Modal and Hugging Face). An answer is kept only if the
  checker passes it: strict JSON and bounds, geometry and size ranges, and the MuJoCo stages.
- Size ranges the checker uses for training names: web evidence gathered with Firecrawl, reviewed by the
  participant. They are reviewed estimates, not measurements.
- Replay rows: public prompts from `tatsu-lab/alpaca`, `openai/gsm8k` (train split) and
  `glaiveai/glaive-function-calling-v2`, answered by base Gemma with at most 512 new tokens; 238 answers cut at
  the token limit were dropped.
- Overlap with the eval sets (exact sentences, near duplicates, shared object names): see the contamination
  table `scenespec/results/contamination_v0.json` (`scenespec/analysis/contamination.py`): no eval sentence equals a
  training sentence in any set.

## Limits

- Every object is a box. A target is at most 0.30 m across and an object at most 0.30 m long.
- The size ranges are reviewed estimates, not measurements.
- 2,558 of the 7,767 scene rows use sentences made by swapping a name into a real sentence.

## Sources and licenses

| Source | Use | License |
|---|---|---|
| DROID robot dataset, episode metadata | task sentences | to check (believed CC BY 4.0, not verified) |
| LVIS v1 category list | object names | CC BY 4.0 |
| YCB object and model set, arXiv:1502.03143, Table II | object names and published sizes | to check |
| `tatsu-lab/alpaca` | replay prompts | CC BY-NC 4.0 by its dataset card (to confirm) |
| `openai/gsm8k`, train split | replay prompts | MIT |
| `glaiveai/glaive-function-calling-v2` | replay prompts | Apache-2.0 by its dataset card (to confirm) |
| `google/gemma-4-26B-A4B-it` | wrote scene answers and all replay answers | to check (the base model's terms) |
| `openai: gpt-6.2-sol` | wrote scene answers | OpenAI terms of use |
| Web pages read through Firecrawl | size evidence; only reviewed ranges are stored, with source links | per site |

Team lead: @ChideraIbe123.
