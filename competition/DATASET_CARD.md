---
language: [en]
license: other
license_name: mixed
task_categories: [text-generation]
tags: [white-circle-halo-competition, robotics, halo, mujoco, scene-generation]
size_categories: [10K<n<100K]
configs:
- config_name: sft_multi_v1
  default: true
  data_files:
  - split: train
    path: scenespec/multi/data/sft_multi_v1.jsonl
- config_name: sft_v12
  data_files:
  - split: train
    path: scenespec/data/sft_v12.jsonl
- config_name: scenes_6000
  data_files:
  - split: train
    path: scenes_v0/scenes.jsonl
---

# Training files and 6,000 checked scenes for the scene spec adapter

Training rows that teach Gemma 4 26B-A4B to turn a robot task sentence into a JSON scene spec that MuJoCo builds and
a staged checker verifies, plus 6,000 scenes the model made and the checker judged, and the earlier training sets,
saved answers, pictures and videos of the project.

**This dataset was made for the White Circle Halo competition (track `ft-gemma`) and used to train with Halo 1.3.0.**

Team lead: @ChideraIbe123

Model: [Chidera123/gemma4-26b-a4b-lora-main](https://huggingface.co/Chidera123/gemma4-26b-a4b-lora-main) ·
Code: [github.com/ChideraIbe123/halo](https://github.com/ChideraIbe123/halo) (folder `scenespec/`)

`scenespec/data/sft_v3u.jsonl`, `sft_v5.jsonl`, `sft_v6a.jsonl`, `sft_v6b.jsonl` and `sft_v7.jsonl` are held only here, not in the code repo: `scenespec/build_training_set_v10_mix.py`, `build_training_set_v11.py`, `trial/build_set_second.py` and `tasks/build_heldout_v1_names.py` download the ones they read through `scenespec/large_files.py`, and `python -m scenespec.large_files --fetch <name>` fetches any of them by hand.

The viewer previews three configs: `sft_multi_v1` (the training set of the final entry), `sft_v12` and
`scenes_6000`.

## Files

| File or folder | What it holds | Rows | Trained the final entry |
|---|---|---|---|
| `scenespec/multi/data/sft_multi_v1.jsonl` | The training set of the final entry: every row of `sft_v12.jsonl` plus 6,000 multi-object rows (3,000 clutter tasks, 3,000 two-object tasks, spec version 1). sha256 `59f5e51e74e17d1c499dd063e97646204c0b3be82b9e57352a41852fd112f386` | 26,679 | **yes** |
| `scenespec/data/sft_v12.jsonl` | Set v12: 13,230 scene rows, 5,186 size rows, 2,263 replay rows. sha256 `922b2db8f64b98dbb7bd338dad23f51984182e6cfc1fa5a9cd20bfeabc0c8b29`. Trained the adapter in the model repo's `v12` folder | 20,679 | yes, as part of `sft_multi_v1` |
| `scenespec/data/sft_v11.jsonl` | Set v11: the 7,767 scene rows of v3u and 962 replay rows. Trained the `v11` adapter, which made the 6,000 scenes | 8,729 | no (all its rows are in v12) |
| `scenespec/data/sft_v3u.jsonl`, `sft_v3u_verified.jsonl` | Set v3u: scene rows for 146 object names (training file, and the same rows with task, contract, proposer and spec). Trained the `v3u` adapter | 7,767 each | no (all its rows are in v11) |
| `scenespec/data/sft_v1.jsonl` to `sft_v9.jsonl`, `sft_v3_new.jsonl`, `sft_v5_new.jsonl`, `sft_v6a.jsonl`, `sft_v6b.jsonl`, each with its `_verified.jsonl` | Earlier training sets of the experiments: v1 1,610; v2 5,065; v3 4,316; v3_new 2,738 (verified 2,708); v4 4,316; v5 10,473; v5_new 2,706; v6a 9,867; v6b 6,511; v7 7,767; v8 14,278; v9 11,108 | as listed | no |
| `scenespec/data/sft_smoke_v0.jsonl`, `sft_smoke_v1.jsonl` and their `_verified.jsonl` | Small sets for the first training smoke tests | 88; 163 | no |
| `scenes_v0/scenes.jsonl` | The 6,000 scenes: task sentence, contract, the model's spec and every checker verdict (stages 1 to 4). Made by the `v11` adapter with three fast donors, not the final adapter | 6,000 | no |
| `scenes_v0/mjcf.tar.gz` | The MuJoCo file of every scene that passes stages 1 to 3, gzipped (the archive also holds macOS `._` metadata files, which can be ignored) | 5,826 files | no |
| `scenes_v0/summary.json`, `pictures.json`, `pictures/`, `montage.jpg` | Counts of the run; 200 rendered pictures and their index; one montage | 200 pictures | no |
| `scenespec/results/` (114 files) and `scenespec/results/hf/` (17 files) | Saved answers and checker results of earlier experiments: base Gemma, few-shot Gemma, gpt-6.2-sol as teacher, earlier adapters | JSON, one file per run | no |
| `scenespec/media/pictures/`, `clips/` | Rendered dev scenes: 12 pictures and 4 clips | 16 files | no |
| `scenespec/media/gallery_v3u/` | A gallery of the v3u adapter's scenes: 45 pictures, 4 clips and its page | 51 files | no |
| `scenespec/media/meshes_v0/`, `meshes_v1/`, `mesh_sheet_v0.png`, `mesh_sheet_v1.png` | Display meshes for pictures only (YCB, Google Scanned Objects, Objaverse), each folder with its `NOTICE.txt` | 16; 71 files | no |
| `video_v0/` | Every version of the entry video with its frames, GIFs and shot lists. **`entry_video_v11.mp4` is the final video** (also at https://youtu.be/kJhezc3-rQQ) | 85 files | no |
| `MUJOCO_LOG.TXT` | A MuJoCo warning log uploaded by mistake; no data | | no |

## Row format

Every training file has the same two fields: `prompt`, a list of two chat messages (the user's task prompt and the
assistant's answer; in the 750 replay rows with a tool call the assistant message carries `tool_calls` instead), and
`tools`, a JSON string of tool declarations for those 750 rows and `null` for every other row. One real row of `sft_multi_v1.jsonl` (a single-object scene row; the user message is
shortened here at "[...]", it is 1,440 characters in the file):

```json
{"prompt": [{"role": "user", "content": "You set up a tabletop scene for a robot arm simulator. The robot must pick up one object and put it inside one target.\n\nTask: \"pick up the lightning av digital adapter and put it in the bowl\"\nObject to move: lightning av digital adapter\nTarget: bowl\nGoal: the object ends up inside the target.\n\n[...]"}, {"role": "assistant", "content": "{\"version\": 0, \"object\": {\"shape\": \"box\", \"size_m\": [0.115, 0.04, 0.012], \"xy_m\": [0.43, -0.14], \"yaw_rad\": 0.0}, \"target\": {\"kind\": \"container\", \"footprint\": \"round\", \"half_m\": 0.085, \"height_m\": 0.055, \"xy_m\": [0.58, 0.12]}}"}], "tools": null}
```

The answer is a box 11.5 cm long, 4 cm wide and 1.2 cm tall, and a round bowl 17 cm across and 5.5 cm tall; units
are metres and radians. A multi-object row (spec version 1) lists 2 to 4 named boxes in `objects`, one `target` and
the names of the objects to move in `task_objects`.

## How the rows were made

- **Generator:** `scenespec/build_training_set_v12.py`, on top of `scenespec/build_training_set_v11.py` (whose
  scene rows are those of set v3u, built by `scenespec/build_training_set_v3.py`). Multi-object rows:
  `scenespec/multi/build_rows.py`, with no model: verified single-object scenes combined, the added objects placed
  by trial, kept only if the multi-object checker passes stages 1 to 3.
- **Task sentences:** real DROID task strings, and sentences made by swapping a new object name into a real DROID
  training sentence. 2,558 of the 7,767 scene rows of v3u use swapped sentences.
- **Scene answers:** proposed by `openai: gpt-6.2-sol`, by `google/gemma-4-26B-A4B-it` with a few-shot prompt and
  by that model with our earlier LoRA adapters (run on Modal and Hugging Face). Set v12 adds 5,463 scene rows for
  2,788 further object names: a training row with the name swapped in and a size inside the name's range in the size
  table. 2,934 object names have a scene row.
- **Size table and its sources:** `scenespec/data/size_table_v1.json` (`scenespec/tasks/build_size_table.py`):
  7,775 object names from LVIS, THINGS, Open Images, Objects365, DROID task strings and WordNet, with size ranges
  that `openai: gpt-6.2-astra` and `xai: grok-4.7` agree on; not hand reviewed. The 5,186 size rows ask for one
  training name's size and answer with its typical size. The checker's size ranges for dev and test names come from
  web evidence gathered with Firecrawl and reviewed by the participant; they are reviewed estimates, not
  measurements.
- **Checker filter:** an answer is kept only if it passes every checker stage it can be judged on: strict JSON and
  bounds, geometry and size ranges, and the MuJoCo stages (MuJoCo 3.17.0, Menagerie at commit 370c4396).
- **Held-out names kept out:** 2,589 names of the size table are held out of every row
  (`scenespec/data/names_v12_split.json`, seed 20261206); the other 5,186 are the training part. No held-out name is
  in any new row of v12.
- **Replay rows:** 750 tool-call, 750 math, 450 format and 313 instruction prompts from `tatsu-lab/alpaca`,
  `openai/gsm8k` (train split) and `glaiveai/glaive-function-calling-v2`, answered by base Gemma with at most 512
  new tokens; 437 answers cut at the token limit were dropped.
- **Contamination check** (`scenespec/results/contamination_v2.json`, `scenespec/analysis/contamination.py`,
  against `sft_multi_v1.jsonl`): **no eval sentence equals a training sentence in any set** (dev, dev2, test and its
  three buckets, fresh, set A, set B and both generated sets of 1,000: 0 exact matches each). The test set's
  unseen-object bucket (130 tasks, 38 names), set A and set B (70 names each) and the unseen half of the generated
  sets (229 names) share no object name with training. Near duplicates (word-set Jaccard 0.8 or more) are counted
  too: for example 36 of 300 test sentences.

## Limits

- Every object is a box. A target is at most 0.30 m across and an object at most 0.30 m long.
- The size ranges are estimates, not measurements.
- The 6,000 scenes were made by an earlier adapter (v11), not the final one.

## Sources and licenses

The dataset has no single license: each part keeps the license of its source. Rows built from `tatsu-lab/alpaca`
prompts are **CC BY-NC 4.0 (non-commercial)**. Names from Objects365 and THINGS are **for academic use**. Answers and
size ranges written by OpenAI and xAI models are **subject to those providers' terms**. Check these before any
commercial use.

| Source | Use | License | Link |
|---|---|---|---|
| DROID robot dataset, episode metadata | task sentences | CC BY 4.0 | https://droid-dataset.github.io/ |
| `lerobot/droid_100` | real DROID frames in the videos | MIT on its dataset card (DROID itself CC BY 4.0) | https://huggingface.co/datasets/lerobot/droid_100 |
| LVIS v1 category list | object names | CC BY 4.0 | https://www.lvisdataset.org/ |
| YCB object and model set, arXiv:1502.03143, Table II | object names and published sizes; display meshes | CC BY 4.0 | https://registry.opendata.aws/ycb-benchmarks |
| Open Images V7 boxable classes | object names of the size table | CC BY 4.0 (annotations) | https://storage.googleapis.com/openimages/web/factsfigures_v7.html |
| WordNet 3.1 | object names and definitions of the size table | WordNet license | https://wordnet.princeton.edu/license-and-commercial-use |
| Objects365 categories | object names of the size table | CC BY 4.0 annotations; **academic use only** | https://www.objects365.org/download.html |
| THINGS concept list | object names of the size table | **academic use** | https://osf.io/jum2f/ |
| `tatsu-lab/alpaca` | replay prompts | **CC BY-NC 4.0 (non-commercial)**; these rows carry it | https://huggingface.co/datasets/tatsu-lab/alpaca |
| `openai/gsm8k`, train split | replay prompts | MIT | https://huggingface.co/datasets/openai/gsm8k |
| `glaiveai/glaive-function-calling-v2` | replay prompts | Apache 2.0 | https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2 |
| `google/gemma-4-26B-A4B-it` | wrote scene answers and all replay answers | Apache 2.0 | https://ai.google.dev/gemma/docs/gemma_4_license |
| `openai: gpt-6.2-sol`, `openai: gpt-6.2-astra` | scene answers; size ranges of the size table | model output, **subject to OpenAI's terms** | https://openai.com/policies/services-agreement/ |
| `xai: grok-4.7` | size ranges of the size table | model output, **subject to xAI's terms** | https://x.ai/legal/terms-of-service-enterprise |
| Google Scanned Objects | display meshes | CC BY 4.0 | https://fuel.gazebosim.org/1.0/GoogleResearch |
| Objaverse 1.0 (Sketchfab models) | display meshes, each credited in `meshes_v1/NOTICE.txt` | CC BY 4.0 each | https://objaverse.allenai.org/ |
| `nvidia/USDCraft-10K` | object shapes drawn in the videos and pictures | Apache 2.0 | https://huggingface.co/datasets/nvidia/USDCraft-10K |
| MuJoCo Menagerie at commit 370c4396 | Franka Panda (Apache 2.0) and Robotiq 2F-85 (BSD-2-Clause) models for the checker | Apache 2.0 / BSD-2-Clause | https://github.com/google-deepmind/mujoco_menagerie |
| Web pages read through Firecrawl | size evidence; only reviewed ranges are stored, with source links | per site | the source link of each range |
