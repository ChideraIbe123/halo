# Commands

Train (run.command, one H200, about 52 minutes; prints the adapter folder)

```bash
python -m scenespec.train_plain --data scenespec/multi/data/sft_multi_v1.jsonl --tools_field tools --name run-m1 --out_dir /tmp/ckpt --report /tmp/ckpt/run-m1_train.json --epochs 2 --seed 0
```

Eval on the test set (finetune.eval_command; the last line printed is the judged score)

```bash
python -m scenespec.eval --data scenespec/data/test_v0.jsonl --sizes scenespec/data/sizes_v3_test_reviewed.json --frozen_test_ok --seed 0 --bootstrap_mujoco --adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote
```

Eval of base Gemma (the same command with no adapter)

```bash
python -m scenespec.eval --data scenespec/data/test_v0.jsonl --sizes scenespec/data/sizes_v3_test_reviewed.json --frozen_test_ok --seed 0 --bootstrap_mujoco
```

Generate fresh items (no network, no model; a new seed gives new items)

```bash
python -m scenespec.make_items --n 1000 --seed <seed> --out items.jsonl --sizes_out items_sizes.json
```

Eval on fresh items

```bash
python -m scenespec.eval --data items.jsonl --sizes items_sizes.json --seed 0 --bootstrap_mujoco --adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote
```

One hand-written task

```bash
python -m scenespec.make_items --sentence "put the stapler in the box" --out one.jsonl --sizes_out one_sizes.json
```

Eval on dev

```bash
python -m scenespec.eval --data scenespec/data/dev_v0_plus_dev2_v0.jsonl --sizes scenespec/data/sizes_v3_names_reviewed.json --seed 0 --bootstrap_mujoco --adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote
```

Fetch the training set by hand (the training command does it itself)

```bash
python -m scenespec.large_files --fetch sft_v12
```

Rebuild the training set rows (CPU)

```bash
python -m scenespec.build_training_set_v12 rows --answers <base answers to replay_prompts_v12.jsonl>
```

Contamination table

```bash
PYTHONPATH=. python -m scenespec.analysis.contamination --out scenespec/results/contamination_v1.json
```

Rebuild this folder

```bash
python -m scenespec.analysis.writeup_material --pictures <scale run folder>
```

Source: competition/submission.yaml (run.command, finetune.eval_command), competition/SUBMISSION.md, module docstrings.
