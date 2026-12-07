# RL handoff (2026-12-04; updated 2026-12-07: the RL work starts from the judged adapter, trained on set v12 plus 6,000 multi-object rows, seed 0)

Facts and commands for the RL work. Nothing here is public. The test set (`scenespec/data/test_v0.jsonl`), the
fresh set (`fresh_v0`) and set B of the bigger held-out set stay unscored and are never staged into a job.

## Score an adapter on dev with the official method on

One H200, the Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), from the repository root, about 13
minutes (job `m_v12s0`: about 780 s for dev). `HF_TOKEN` is needed while the repos are private.

```bash
python -m scenespec.eval --data scenespec/data/dev_v0_plus_dev2_v0.jsonl \
  --sizes scenespec/data/sizes_v3_names_reviewed.json --seed 0 --bootstrap_mujoco \
  --adapter <adapter folder or Hub id> --self_splice --donor_vote --out <result.json>
```

- It prints one JSON line per system: `plain` first (the adapter alone), `self-splice`, then `donor vote` (three
  fast donors). The last line is the judged score. The official adapter gives 198 plain, 212 with the
  self-splice and 220 with the donor vote, of 257.
- The 257 tasks are dev (ids `dev_v0_*`, 182 tasks) and dev2 (ids `dev2_v0_*`, 75 tasks). The dev2 count is read
  from `--out`: `donor_vote.results` rows whose id starts with `dev2_v0_` and whose `passed` is true.
- `--vote_names <names.json>` is the list of object names with a scene row in training; the vote leaves those
  names alone. Default: `scenespec/data/train_names_v12.json` (2,934 names). An adapter trained on other names passes
  its own list.
- With a local MuJoCo, `--menagerie <mujoco_menagerie folder>` replaces `--bootstrap_mujoco`.
- Saved answers can be rescored on CPU: `--answers <outputs.json>` in place of `--adapter` (format
  `{"outputs": {id: {"greedy": text}}}`).
- One greedy answer per task, stages 1 to 3. The scorer is not changed.

## Where the files are

| What | Where |
|---|---|
| Official adapter (v12 plus multi-object rows, seed 0) | Hub model repo `Chidera123/gemma4-26b-a4b-lora-main`, at the root (private); on the Modal volume `halo-runs` at `adapters/run-m1`. Earlier adapters: folders `v12`, `v11` and `v3u` |
| Training rows | `scenespec/multi/data/sft_multi_v1.jsonl` (26,679 rows: set v12 plus 6,000 multi-object rows; not in git: `python -m scenespec.large_files --fetch sft_multi_v1`); the v12 part alone is `scenespec/data/sft_v12.jsonl`; scene row task fields in `sft_v3u_verified.jsonl` and `sft_v12_scenes_verified.jsonl` |
| Training command | `python -m scenespec.train_plain --data scenespec/multi/data/sft_multi_v1.jsonl --tools_field tools --name <name> --out_dir <dir> --report <report.json> --epochs 2 --seed 0` (about 85 minutes on one H200) |
| Name split | `scenespec/data/names_v12_split.json`: 2,589 held-out names that must stay out of every training row and every RL prompt; the generator's unseen bucket draws only from them |
| Fresh items | `python -m scenespec.make_items --n 1000 --seed <seed> --out items.jsonl --sizes_out items_sizes.json` |
| Rescored answer pool | `scenespec/results/rl_pool_v0.jsonl`, 58.8 MB, not in git: `python -m scenespec.large_files --fetch rl_pool` |
| Pool export script | `scenespec/analysis/rl_pool.py` |
| Dev tasks | `scenespec/data/dev_v0_plus_dev2_v0.jsonl` |
| References for dev | `scenespec/data/sizes_v3_names_reviewed.json` |
| Prompt | `scenespec/prompt.py`, `build_prompt` |
| Checker, stages 1 to 3 | `scenespec/checker.py`, `scenespec/geometry.py`, `scenespec/simcheck.py` |
| Self-splice | `scenespec/vote.py` |
| Large files, list and download | `scenespec/large_files.json`, `scenespec/large_files.py`; dataset repo `Chidera123/gemma4-lora-main-files` (private) |

The pool: 29,942 distinct parsable answers for the 2,744 v3u training tasks, 20,169 pass and 9,773 fail. Sources:
the teacher (13,242 pass, 6,284 fail) and base Gemma with a few-shot prompt (6,927 pass, 3,489 fail). Each line
holds `id`, `prompt`, `answer`, `passed`, `first_failed_check` (null on a pass), `object_size_m`, `failed_checks`,
`source`, `object_name`, `target_name`. Scored on stages 1 to 3 against the references the training rows were
filtered with. First failed check: target size 4,180, object size 4,052, fit 743, overlap at start 347, grasp
width 259, out of bounds 175, wrong keys 15, target kind 2. No dev, test, fresh or held-out task is in it.

## Rule for a new adapter

As logged in DECISIONS.md on 2026-12-04: it replaces the official adapter only if, with the official method on,
the mean of two seeds beats the official entry by 8 or more on the pooled 257 and is not below it on dev2. The
official entry stands at 220 of 257 with the donor vote and 53 on dev2. Other marks of the entry: set A
168 of 210, generated items of seed 20261208 690 of 1,000 (seen 452, unseen 238); multi-object second test 155 of 300. After
v13, the last training experiment, only a model from the RL work can replace the adapter (2026-12-06).

## Two points for the RL design

- For names with no reference, reward the reference-free checks plus agreement with the donor vote size.
- The FAQ says a single-turn generator scored by White Circle in offline GRPO can qualify for the Best use of
  White Circle track.
