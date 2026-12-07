# Hugging Face log

One entry per Hugging Face Jobs run or other paid Hugging Face use, failed and cancelled ones included. Private
backups to Hub repos are logged in MODAL_LOG.md, where the upload jobs ran.

## Running total

| Jobs | GPU hours | Dollars spent |
|---|---|---|
| 8 | 2.04 H200 (7,361 s) | about 10.22 (estimate: running seconds at 5.00 dollars an hour; credit read by the participant on 2026-12-02 before it: 139.62; one unrelated a100-large job that day is not ours) |

## Rules for this platform

- Cleared for use by the participant on 2026-12-02. The Hugging Face docs say a local folder passed with `-v` is
  synced to the account's private jobs-artifacts bucket.
- The project idea stays out of job names and labels. The token is passed as a secret. A staged checkout never
  holds the frozen test set. Outputs go to a private bucket.
- The default job timeout is 30 minutes: every job sets `--timeout`, chosen so the job cannot pass its money cap.
- Flavor for our work: `h200` with image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, as the Halo doc lists.

## Entries

### 2026-12-02, about 18:10 CST. `hf jobs hardware` (no cost)

- Run by Claude Code with the local `hf` CLI, version 2.5.0. It works without a login.
- `h200`: 1x H200 (141 GB), 23 vCPU, 256 GB RAM, 3,000 GB storage, **5.00 dollars an hour** (0.0833 a minute).
- For comparison: `h200x2` 10.00, `a100-large` 2.50, `rtx-pro-6000` 2.75 dollars an hour.
- At 5.00 an hour an H200 second costs 0.0014 dollars. Modal has cost about 0.002 a second of function time by
  the participant's balance readings, so the same run should cost about 30 percent less here, before image pull
  and model download time, which Modal's warm volume avoids.

### 2026-12-02, 18:22 to 18:23 CST. Smoke test `smoke-h200` (one h200)

- Started by: Claude Code, on the participant's go (cap 1.00 dollar), after the participant gave a token. The
  token is in the ignored `.env` file only and was passed to the job as a secret.
- Job `Chidera123/6b10b637219d723235d55944`, flavor `h200`, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`,
  timeout 12 minutes. No local folder was uploaded. The job name and the prompt say nothing about the project.
- What it did: downloaded base Gemma (pinned revision) to the job's own disk, loaded it in bf16, wrote one greedy
  answer, saved a small report to the private bucket `Chidera123/runs-private` (created for this, private: true).
- Timings: scheduling 6 s, running 52 s, 59 s in all. Inside the script: download 27.9 s, load 14.3 s, 43.9 s
  total. GPU "NVIDIA H200", peak 51.7 GB allocated, torch 2.11.0+cu130. The answer was "ready".
- Cost: not read. Estimate: about 0.07 dollars (52 s at 5.00 dollars an hour).
- What this shows: the Halo image starts in seconds here, the gated model downloads in under half a minute, and
  the eval's model-loading path works on this platform. Not yet tested here: the eval command itself, a mounted
  checkout, the MuJoCo bootstrap, an adapter.

### 2026-12-02, 18:30 to 18:41 CST. Two inference jobs, `infer-a` and `infer-b` (one h200 each)

- Started by: Claude Code, on the participant's go (cap 6.00 dollars together). Estimate before: 1.65 dollars.
- Both: image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, flavor `h200`, token as a secret, outputs to the
  private bucket `Chidera123/runs-private`. The checkout was staged without the frozen test set and without the
  results folder and passed with `-v`; job names say nothing about the project. Script `scenespec/infer_plain.py`.
  The adapter was read from the private Hub repo with the same token.
- `infer-a`, job `6b10b81c2568543f63de3b69`, timeout 25 minutes: tuned v3 with the earlier-examples few-shot prompt
  in front, one greedy answer on 257 tasks, batch 4. Running 659 s (generation 597.8 s), peak 62.5 GB.
- `infer-b`, job `6b10b81d219d723235d55d18`, timeout 30 minutes: tuned v3 at adapter strength 1.0, 0.75 and 0.5, one
  greedy answer on the 157 unseen tasks, batch 8, one model load. Running 603 s (generation 206.4, 167.8 and
  166.1 s), peak 53.8 GB. 115 LoRA layers scaled.
- Cost: not read. Estimate: 0.92 and 0.84 dollars, 1.76 together (running seconds at 5.00 dollars an hour).
- Problems: none. Scheduling took 7 s; the 51.6 GB of weights downloaded at about 3 GB a second.
- Results: `scenespec/results/hf/`. Scores in GEMMA_LOG.md.

### 2026-12-02, 18:54 to 19:00 CST. `infer-c`: strength 0.75 on the other 100 dev tasks, and the saved-adapter check

- Started by: Claude Code, on the participant's go (cap 0.50 dollars). Estimate: 0.30 dollars; I launched it
  before stating the estimate and stated it straight after.
- Job `6b10bdd7219d723235d56a92`, flavor `h200`, timeout 6 minutes so it could not pass the cap. Same image, secret,
  staging and bucket as the earlier jobs.
- Two steps in one job: (1) tuned v3 at run-time strength 0.75 on the 100 seen-object and unseen-pair dev tasks,
  generation 147.9 s; (2) a copy of the adapter saved with `lora_alpha` multiplied by 0.75
  (`adapters/v3_scale075` in the private bucket), loaded from disk and run on the first 40 unseen tasks, 57.9 s.
- Running 296 s. Cost: not read. Estimate: about 0.41 dollars.
- Result: the saved adapter's 40 answers are identical to the run-time strength 0.75 answers. Scores in GEMMA_LOG.md.

### 2026-12-02, 19:18 to 19:47 CST. `train-d`: training on Hugging Face Jobs, then scoring (one h200)

- Started by: Claude Code, on the participant's go (cap 7.00 dollars). Estimate before: 2.45 dollars.
- Job `6b10c34f219d723235d57703`, flavor `h200`, timeout 75 minutes (at most 6.25 dollars). Same image, secret,
  staging and private bucket as before; the name says nothing about the project.
- What ran: `pip install whitehalo==1.3.0`, then `scenespec/train_plain.py` (Halo 1.3.0 SFT at `/workspace`
  through whitehalo, the settings of the Modal runs) on 7,767 rows for 2 epochs, then `scenespec/infer_plain.py`
  with the new adapter: one greedy answer on the 257 dev tasks.
- Timings: running 1,762 s in all. Training 1,349.7 s for 3,884 steps (0.35 s a step), scoring 314.6 s.
- Cost: not read. Estimate: about 2.45 dollars.
- Problems: none. A liger_kernel import warning appears in the log and did not stop the run.
- Outputs in the private bucket: `runs/d_train.json`, `runs/d_train.log`, `runs/d_dev.json`, `adapters/run-d/`.
- This is the first Halo training run on this platform: the same script path as on Modal works here unchanged.

### 2026-12-02, 19:57 to 20:07 CST. `infer-e`: estimates for the labeling rule (one h200)

- Started by: Claude Code, on the participant's go (cap 1.00 dollar). Estimate before: 0.74 dollars.
- Job `6b10cc982568543f63de6131`, timeout 12 minutes. One task for each of the 146 training names: base Gemma with
  the earlier-examples few-shot prompt (batch 4), then tuned v2 read from its private Hub repo (batch 8).
- Running 545 s. Cost: not read. Estimate: about 0.76 dollars.
- Results: `scenespec/results/hf/e_fewshot.json`, `e_v2.json`.

### 2026-12-02, about 20:00 CST. Private Hub backup of v3u, with a visibility mistake

- The v3u adapter (from the private bucket) and its training data were uploaded with the local `hf` CLI to
  `Chidera123/scenespec-gemma4-26b-a4b-lora-v3u` and `Chidera123/scenespec-sft-v3u`. No compute cost.
- The create command failed and the upload created both repos public. They were public for about 15 seconds
  (01:59:59 to about 02:00:12 UTC, 2026-12-03) before being set private. Verified after: `private: true`, 401
  without a token, 0 downloads. Details in DECISIONS.md.

### 2026-12-02, 20:10 to 20:45 CST. `infer-f1` and `infer-f2`: estimates for the pooled names (one h200 each)

- Started by: Claude Code, on the participant's go (cap 12.00 dollars for this step). Estimate before: 3.20 and 2.10 dollars.
- 1,116 tasks: three swapped sentences for each of the 372 pooled names. Same image, secret, staging and bucket.
- `infer-f1`, job `6b10ceea219d723235d589e2`, timeout 50 minutes: base Gemma with the earlier-examples few-shot
  prompt, one greedy answer, batch 4. Running 2,099 s (generation 2,042.6 s).
- `infer-f2`, job `6b10ceea219d723235d589e4`, timeout 35 minutes: the context hint from base Gemma (generation
  79.4 s), then v3u read from the private bucket, one greedy answer (1,176.7 s). Running 1,345 s.
- Cost: not read. Estimate: 2.92 and 1.87 dollars, 4.78 together.
- Results: `scenespec/results/hf/f_fewshot.json`, `f_hint.json`, `f_v3u.json`.

### 2026-12-02, 22:20 to 22:42 CST. `infer-g1` and `infer-g2`: estimates for the second pool (one h200 each)

- Started by: Claude Code, on the participant's go (stop and tell if this part passes 10 dollars). Estimate before: 2.50 and 1.50 dollars.
- 1,176 tasks: three swapped sentences for each of 392 names, the object named with its definition. Same image,
  secret, staging (no test set, no results) and private bucket; names say nothing about the project.
- `infer-g1`, job `6b10ee0e2568543f63de95d9`, timeout 45 minutes: base Gemma with the earlier-examples few-shot
  prompt, one greedy answer, batch 8. Running 1,272 s.
- `infer-g2`, job `6b10ee0e2568543f63de95db`, timeout 30 minutes: the context hint from base Gemma (generation
  87.8 s, batch 16), then v3u from the private bucket, one greedy answer (664.7 s, batch 16). Running 837 s.
- Cost: not read. Estimate: 1.77 and 1.16 dollars, 2.93 together.
- Results: `scenespec/results/hf/g_fewshot.json`, `g_hint.json`, `g_v3u.json`.

### 2026-12-02, 22:54 to 23:02 CST. `infer-h`: proposers for the v5 rows (one h200)

- Started by: Claude Code, on the participant's go. Estimate before: 0.60 dollars. Timeout 15 minutes.
- Job `6b10f5f5219d723235d5cfb5`. 194 tasks that had no passing teacher answer: base Gemma with the strict
  few-shot examples (batch 8), then v3u (batch 16), one greedy answer each. Running 445 s.
- Cost: not read. Estimate: 0.62 dollars.
- Results: `scenespec/results/hf/h_fewshot.json`, `h_v3u.json`.

### 2026-12-02, 23:02 to 23:38 CST. `train-i`: v5 training, then scoring (one h200)

- Started by: Claude Code, on the participant's go. Estimate before: 3.10 dollars. Timeout 60 minutes (at most 5.00).
- Job `6b10f7d6219d723235d5d6ec`. `pip install whitehalo==1.3.0`, `scenespec/train_plain.py` on 10,473 rows for
  2 epochs (5,238 steps, 1,716.5 s), then `scenespec/infer_plain.py` with the new adapter on the 257 dev tasks
  (322.5 s). Running 2,138 s. The same settings and script as `train-d`.
- Cost: not read. Estimate: 2.97 dollars.
- Problems: none.
- Outputs in the private bucket: `runs/i_train.json`, `runs/i_train.log`, `runs/i_dev.json`, `adapters/run-i/`.

### 2026-12-02, 22:54 and 23:38 CST. Private Hub repos for v5

- `hf repos create ... --private` for `Chidera123/scenespec-gemma4-26b-a4b-lora-v5` and
  `Chidera123/scenespec-sft-v5` (dataset). Checked right after creation and again before each upload:
  `private: true`, 401 without a token. Uploaded after that. No public exposure this time. No compute cost.

### Running total, end of 2026-12-02

- This session's four jobs: about 6.52 dollars (part 1: 3.59; part 2: 2.93). All twelve jobs so far: about 16.7
  dollars by my estimate (running seconds at 5.00 dollars an hour). The billing page is the truth.

### 2026-12-03, 02:23 to 03:12 CST. `infer-j0` to `infer-j3`: base Gemma's own answers for the training tasks (four h200)

- Started by: Claude Code, on the participant's go (expected about 30 dollars; stop if the request's total would
  pass 45). Estimate before: 16 to 18 dollars for the four. Timeout 75 minutes each (at most 25 dollars).
- Jobs `6b1126df2568543f63defc21`, `6b1126e02568543f63defc23`, `6b1126e0219d723235d62e1b`, `6b1126e12568543f63defc25`.
  Same image, secret, staging (no test set, no results) and private bucket; names say nothing about the project.
- Each: 939 of the 3,756 tasks (every fourth), base Gemma with the earlier-examples few-shot prompt, batch 8, one
  greedy answer and three sampled answers (temperature 0.7, top_p 0.95, seed = shard number). Generation 2,838 to
  2,898 s (3.0 to 3.1 s a task), peak 115.7 GB. Running 2,907, 2,957, 2,915 and 2,893 s.
- Cost: not read. Estimate: 16.21 dollars (11,672 running seconds at 5.00 dollars an hour).
- Problems: none. Results: `scenespec/results/hf/j0_gen.json` to `j3_gen.json`.

### 2026-12-03, 02:23 to 03:51 CST. `train-k`, `train-l`, `train-m`: v5 second seed, v6a, v6b (one h200 each)

- Started by: Claude Code, on the participant's go (expected about 9 dollars). Estimates before: 3.00, 2.85 and
  2.10 dollars. Timeouts 60, 60 and 50 minutes.
- `train-k`, job `6b1126ed219d723235d62e27`: `sft_v5`, seed 1 (new `--seed` option of `train_plain.py`; every
  earlier run is seed 0). Training 1,735.4 s, scoring 309.6 s, running 2,145 s.
- `train-l`, job `6b1133632568543f63df13a5`: `sft_v6a`, 9,867 rows. Training 1,635.3 s, scoring 311.0 s, running 2,045 s.
- `train-m`, job `6b1133632568543f63df13a8`: `sft_v6b`, 6,511 rows. Training 1,119.3 s, scoring 303.1 s, running 1,520 s.
- All three: `pip install whitehalo==1.3.0`, `scenespec/train_plain.py` with the v5 settings, 2 epochs, then one
  greedy answer on the 257 dev tasks with the new adapter.
- Cost: not read. Estimate: 2.98, 2.84 and 2.11 dollars, 7.93 together.
- Problems: none. Outputs in the private bucket: `runs/{k,l,m}_train.json`, `_train.log`, `_dev.json`,
  `adapters/run-k`, `run-l`, `run-m`.

### 2026-12-03, about 03:20 and 03:55 CST. Private Hub repos for v6a, v6b and the v5 second seed

- `hf repos create ... --private` for three model repos (`-lora-v6a`, `-lora-v6b`, `-lora-v5-seed1`) and two
  dataset repos (`scenespec-sft-v6a`, `-v6b`). Checked after creation and before each upload: `private: true`,
  401 without a token. No public exposure. No compute cost.

### Running total, 2026-12-03 04:00 CST

- This request's seven jobs: about 24.14 dollars (generation 16.21, training and scoring 7.93). All nineteen jobs
  so far: about 40.8 dollars by my estimate (running seconds at 5.00 dollars an hour). The billing page is the truth.

### 2026-12-03, 10:49 to 11:21 CST. `train-n` (twice) and `eval-o` (one h200 each); one new private repo

- Started by: Claude Code, on the participant's go (cap 10 dollars for this request). Same image, secret,
  staging (no test set, no results) and private bucket; names say nothing about the project.
- `train-n`, first try, job `6b119d98eac0109646ac6a02`: failed after 5 s. whitehalo picked a read-only mount
  (`/usr/local/nvidia`) as its scratch volume on that node. Cost about 0.01 dollars.
- `train-n`, second try, job `6b119e9eeac0109646ac6b6d`, with `HALO_SCRATCH=/tmp/halo`: `sft_v6b`, seed 1, 2
  epochs, training 1,094.0 s, then one greedy answer on the 257 dev tasks. Estimate before: 2.15 dollars, timeout
  50 minutes. Running 1,475 s. Estimate: 2.05 dollars.
- `eval-o`, job `6b119eb4eac0109646ac6b81`: the eval command three times on the 257 dev tasks (with `--vote`,
  base, plain). Estimate before: 2.70 dollars, timeout 50 minutes. Running 1,585 s. Estimate: 2.20 dollars.
- Cost: not read. Estimate for the three: 4.26 dollars.
- Outputs in the private bucket: `runs/n_train.json`, `n_train.log`, `n_dev.json`, `adapters/run-n/`,
  `runs/o_vote.json`, `o_base.json`, `o_plain.json` and their logs.
- Repo: `hf repos create Chidera123/gemma4-26b-a4b-lora-main --private`; checked `private: true` and 401 without
  a token before the upload and after it. Holds the v3u adapter at the root and the v6b adapter in `aux/`.

### Running total, 2026-12-03 11:30 CST

- All twenty-two jobs so far: about 45.1 dollars by my estimate (running seconds at 5.00 dollars an hour). The
  billing page is the truth.

### 2026-12-03, 11:30 to 12:00 CST. `train-p`, `train-q`: v7 with seeds 0 and 1 (one h200 each)

- Started by: Claude Code, on the participant's go (expected about 6 dollars). Estimate before: 2.45 dollars
  each, 4.90 together. Timeout 60 minutes each.
- Jobs `6b11a7429a452457e185ff3f` and `6b11a7439a452457e185ff41`: `sft_v7`, 7,767 rows, the v3u settings, 2
  epochs (1,264.1 and 1,328.4 s), then one greedy answer on the 257 dev tasks. Running 1,629 and 1,736 s.
  `HALO_SCRATCH=/tmp/halo` set, as since the failed `train-n`.
- Cost: not read. Estimate: 2.26 and 2.41 dollars, 4.67 together.
- Problems: none. Outputs in the private bucket: `runs/{p,q}_train.json`, `_train.log`, `_dev.json`,
  `adapters/run-p`, `adapters/run-q`. No Hub backup repos were made for v7.
- Running total: all twenty-four jobs so far, about 49.8 dollars by my estimate. The billing page is the truth.

### 2026-12-03, 12:20 to 13:16 CST. `train-r`, `train-s`, `infer-t`, `check-u` (one h200 each); one new private repo

- Started by: Claude Code, on the participant's go (cap 18 dollars for this request).
- `train-r` and `train-s`, jobs `6b11b2ffeac0109646ac82a7` and `6b11b3009a452457e1860948`: `sft_v8`, 14,278 rows,
  seeds 0 and 1, 2 epochs (2,367.1 and 2,264.1 s), then the 257 dev tasks once per view. Estimate before: 4.65
  dollars each, timeout 75 minutes. Running 3,254 and 3,072 s. Estimate: 4.52 and 4.27 dollars.
- `infer-t`, job `6b11b300eac0109646ac82b9`: base Gemma, few-shot prompt, thinking on, 157 tasks, batch 16, at most
  1,536 new tokens. Estimate before: 1.40 dollars, timeout 23 minutes (cap 2 dollars). Running 1,048 s. Estimate:
  1.46 dollars. 140 of 157 answers did not finish inside the token limit.
- `check-u`, job `6b11b3ff9a452457e1860a92`: the MuJoCo bootstrap from the mirror only, with a token, then
  `python /workspace/scripts/training/sft.py scenespec/configs/gemma4-26b-a4b-sft-lora.yaml --max_steps=5
  --output_dir=/tmp/ckpt/recipe` from the checkout. Estimate before: 0.35 dollars, timeout 10 minutes. Running
  182 s. Estimate: 0.25 dollars. Both worked: MuJoCo 3.17.0 and 71 robot files from the mirror in 5.6 s and a
  stage 3 pass; the recipe ran 5 steps and exited 0 with the usual counts (45,957,120 trainable parameters, 108
  of 223 excluded, 230 PEFT tensors).
- Cost: not read. Estimate for the four: 10.50 dollars.
- Problem: `hf jobs wait` returned early once because of a rate limit on the account check; the jobs were still
  running. Status is now read with `hf jobs inspect` in a loop.
- Repo: `hf repos create Chidera123/sim-bootstrap-files --type dataset --private`; `private: true` and 401
  without a token checked before the upload and after it. Holds `bootstrap/wheels` (5 wheels), `bootstrap/
  mujoco_menagerie` (71 files with the Panda and Robotiq LICENSE files), `bootstrap/licenses` (the licence files
  inside each wheel; PyOpenGL's wheel has none, its METADATA is kept) and `bootstrap/NOTICE.md`.
- Running total: all twenty-eight jobs so far, about 60.3 dollars by my estimate. The billing page is the truth.

### 2026-12-03, 14:45 to 15:27 CST. `train-v`, `train-w`: v9 with seeds 0 and 1 (one h200 each)

- Started by: Claude Code, on the participant's go (cap 12 dollars). Estimates before: 3.95 and 3.50 dollars.
  Timeout 65 minutes each.
- Jobs `6b11d4da9a452457e1862a59` and `6b11d4dbeac0109646aca7e7`: `sft_v9`, 11,108 rows, the v3u settings, 2
  epochs (1,792.0 and 1,916.7 s), then one greedy answer on the 257 dev tasks with "Advantage: positive"; seed 0
  once more with "Advantage: negative, object size". Running 2,464 and 2,354 s.
- Cost: not read. Estimate: 3.42 and 3.27 dollars, 6.69 together.
- Problems: none. Outputs in the private bucket: `runs/{v,w}_train.json`, `_train.log`, `v_dev_pos.json`,
  `v_dev_neg.json`, `w_dev_pos.json`, `adapters/run-v`, `adapters/run-w`.
- Running total: all thirty jobs so far, about 67.0 dollars by my estimate. The billing page is the truth.

### 2026-12-03, about 16:30 to 17:30 CST. `infer-x`, `infer-y`, `infer-z`, `eval-aa` (one h200 each)

- Started by: Claude Code, on the participant's go (cap 13 dollars for this block). Estimates before: 1.95, 1.25,
  2.10 and 0.90 dollars.
- `infer-x`, job `6b11e551eac0109646acb8ba`: v3u at LoRA strength 0.5 on the 257 dev tasks and at 0.2, 0.3, 0.4,
  0.6, 0.8 on the 157 unseen tasks. Running 1,261 s, 1.75 dollars.
- `infer-y`, job `6b11e5519a452457e18638e0`: v7 seed 0, v7 seed 1 and v5 at strength 0.5 on the 157. Running 725 s,
  1.01 dollars.
- `infer-z`, job `6b11e617eac0109646acb95b`: v3u on the 514 reworded dev sentences; v3u and base Gemma on 360
  regression prompts. Running 1,288 s, 1.79 dollars.
- `eval-aa`, job `6b11e9c1eac0109646acbd63`: the eval command with `--self_splice` on the 257 dev tasks. Running
  654 s, 0.91 dollars.
- Cost: not read. Estimate for the four: 5.46 dollars. Problems: none.
- Running total: all thirty-four jobs so far, about 72.5 dollars by my estimate. The billing page is the truth.

### 2026-12-03, about 17:40 CST. `eval-ab` (one h200); one new private dataset repo

- `eval-ab`, job `6b11ed5beac0109646acc170`: the eval command in its dev form from a fresh clone of the clean
  branch. Estimate before: 0.60 dollars, timeout 15 minutes. Running 388 s, 0.54 dollars. Result 196 of 257.
- Repo: `hf repos create Chidera123/gemma4-lora-main-files --type dataset --private`; `private: true` and 401
  without a token checked before the upload and after it. 171 files, 291 MB.
- Running total: all thirty-five jobs so far, about 73.0 dollars by my estimate. The billing page is the truth.

### 2026-12-03, 21:40 to 22:22 CST. `train-ac`, `train-ad`, `infer-ae`, `eval-af` (one h200 each)

- Started by: Claude Code, on the participant's go (cap 14 dollars for this block).
- `train-ac` and `train-ad`, jobs `6b123634eac0109646ad343b` and `6b1236349a452457e186a95b`: `sft_v10`, 11,328
  rows, seeds 0 and 1, the v3u settings, 2 epochs (1,815.4 and 1,800.2 s), then the 257 dev tasks at strength 1.0
  and 0.5. Estimate before: 3.70 dollars each, timeout 60 minutes. Running 2,492 and 2,490 s. Estimate: 3.46 each.
- `infer-ae`, job `6b12367deac0109646ad34d1`: v3u at strength 0.5 on the 514 reworded sentences; 1,360 regression
  prompts on v3u and on base Gemma, batch 32, at most 1,200 new tokens. Estimate before: 1.95 dollars, timeout 40
  minutes. Running 2,350 s. Estimate: 3.26 dollars. **Over the estimate by 1.31 dollars and within a minute of the
  timeout:** the regression passes took 788 and 881 s, where I had counted about 300 each, and the strength 0.5
  pass took 568 s.
- `eval-af`, job `6b1237b2eac0109646ad3662`: the judged command in its dev form with `--self_splice` from a fresh
  clone of the rebuilt clean branch. Estimate before: 1.00 dollar, timeout 20 minutes. Running 659 s. Estimate:
  0.92 dollars. Result 196 plain and 207 with the self-splice.
- Cost: not read. Estimate for the four: 11.10 dollars of the 14 dollar cap. Outputs in the private bucket:
  `runs/{ac,ad}_train.json`, `_train.log`, `x_a*`, `adapters/run-ac`, `adapters/run-ad`.
- Running total: all thirty-nine jobs so far, about 84.1 dollars by my estimate. The billing page is the truth.

### 2026-12-04. Dataset repo: gallery, result files and the answer pool (no compute)

- `hf upload Chidera123/gemma4-lora-main-files` (commit `1d2c823f`): 59 files, 65.8 MB. `scenespec/results/
  rl_pool_v0.jsonl` (58.8 MB), `scenespec/media/gallery_v3u/` (51 files), and seven result files
  (`hf/ab_clean.json`, `hf/x_ae_reg_base.json`, `hf/x_ae_reg_tuned.json`, `hf/x_af_clean.json`,
  `self_splice_v3_picks.json`, `strength_curve_v3u_picks.json`, `v10_dev_picks.json`).
- Checked before and after the upload: `private: true`, 401 without a token. The repo holds 231 files, 356.6 MB.
  No test or fresh file is in it. Every uploaded file was searched for test, fresh and held-out task ids: none.
- `scenespec/large_files.json` lists 230 files. One fetch tested against the original bytes. No compute cost.

### 2026-12-04, 11:08 to 12:53 CST. `infer-ag`, `infer-ah`, `eval-ai`, `train-aj`, `train-ak`, `infer-al` (one h200 each)

- Started by: Claude Code, on the participant's block of 2026-12-04 (cap 17 dollars). Same image, token as a
  secret, private bucket `runs-private`, names that say nothing about the project. Staging now also leaves out the
  new held-out files, the answer pool, the media folder and two files that name test or fresh objects.
- `infer-ag`, job `6b12f393dccc34da944e5aa9`: base Gemma, the size question on the 157 unseen tasks, thinking off
  and thinking on (4,096 tokens, batch 32). Estimate before: 1.00 dollar, timeout 30 minutes. Running about 1,475
  s. Estimate: 2.05 dollars. **Over the estimate by about 1.05 dollars:** the thinking pass took 1,376 s because a
  batch runs until its longest answer ends, and 3 answers ran to the limit.
- `infer-ah`, job `6b12f4e75f905d9800564e03`: base Gemma and v3u on the 400 new check prompts (655 and 716 s), base
  Gemma on the 1,200 replay prompts (1,048 s). Estimate before: 2.90 dollars, timeout 50 minutes. Running about
  2,520 s. Estimate: 3.50 dollars. **Over the estimate by about 0.60 dollars.**
- `eval-ai`, job `6b12faa95f905d9800565d97`: the eval command with `--self_splice --donor_vote` on the 257 dev
  tasks with the v3u adapter (2,228 s) and with no adapter (253 s). Estimate before: 3.90 dollars, timeout 60
  minutes. Running about 2,500 s. Estimate: 3.45 dollars.
- `train-aj` and `train-ak`, jobs `6b12ff38dccc34da944e7dda` and `6b12ff395f905d9800566d0e`: `sft_v11`, 8,729 rows,
  seeds 0 and 1, 2 epochs (1,501.0 and 1,462.9 s), then the 257 dev tasks at strength 1.0 and 0.5. Estimate
  before: 3.15 dollars each, timeout 55 minutes. Running about 2,343 and 2,271 s. Estimate: 3.25 and 3.15 dollars.
- `infer-al`, job `6b1308f8dccc34da944ea1ce`: v11 seed 0 on the 400 new check prompts (665 s). Estimate before:
  1.10 dollars, timeout 18 minutes. Running about 750 s. Estimate: 1.05 dollars.
- Cost: not read. Estimate for the six: about 16.45 dollars of the 17 dollar cap. Problems: none besides the two
  estimates. Outputs in the private bucket: `runs/ag_*`, `ah_*`, `ai_*`, `aj_*`, `ak_*`, `x_aj_*`, `x_ak_*`,
  `al_*`, `adapters/run-aj`, `adapters/run-ak`.
- Running total: all forty-five jobs so far, about 100.6 dollars by my estimate. The billing page is the truth.

### 2026-12-04. Dataset repo: display meshes and the mesh contact sheet (no compute)

- `hf upload Chidera123/gemma4-lora-main-files` (commit `0d74e737`): 17 files, 12.4 MB. `scenespec/media/meshes_v0/`
  (15 STL meshes from YCB and Google Scanned Objects, CC BY 4.0, and `NOTICE.txt`) and
  `scenespec/media/mesh_sheet_v0.png`.
- Checked before and after: `private: true`, 401 without a token. The repo holds 248 files.
- `scenespec/large_files.json` lists 247 files. One fetch tested against the original bytes. No compute cost.

### 2026-12-04, 13:56 to 14:21 CST. `infer-am`, `infer-an` (one h200 each)

- Started by: Claude Code, on the participant's afternoon block (cap raised to 20.50 dollars; only these jobs).
- `infer-am`, job `6b131af85f905d980056e443`: v11 seed 0 on MMLU 1,000 and GSM8K 300 (715 s). Estimate before:
  1.00 dollar, timeout 17 minutes. Running about 800 s. Estimate: 1.11 dollars.
- `infer-an`, job `6b131afc5f905d980056e44c`: v11 seed 1 on the 400 check prompts (657 s) and on MMLU and GSM8K
  (707 s). Estimate before: 2.10 dollars, timeout 30 minutes. Running about 1,450 s. Estimate: 2.01 dollars.
- Cost: not read. Estimate for the two: 3.12 dollars. This day's eight jobs: about 19.57 dollars of the 20.50 cap.
- Running total: all forty-seven jobs so far, about 103.7 dollars by my estimate. The billing page is the truth.

## 2026-12-07. Self-improvement rounds for the multi-object adapter (Hugging Face Jobs)

| Job | Flavor | What | Estimate, dollars | Minutes | Result |
|---|---|---|---|---|---|
| `6b16eb46d4e4160c761b2e85` (`s0`) | h200 | round 0 adapter: test items (batch 32), then the 4,000 round 1 tasks | 2.6 | 16, cancelled on the participant's stop | test answers saved (167 of 300); round 1 answers lost; about 1.33 dollars |
| `6b16f30dee3e16bc21aff85f` (`s1`) | a100-large | the 4,000 round 1 tasks, batch 32 | 1.75 | 70, hit its time limit | nothing saved; about 2.92 dollars lost (my choice of the A100) |
| `6b170399d4e4160c761bc6a9` (`s1c`) | h200 | the same in four saved parts, batch 64 | 2.8 to 4.9 | 51 | 4,000 answers, about 730 s per 1,000; 2,664 kept; about 4.25 dollars |
| `6b170fb2d4e4160c761c0aa6` (`s1t`) | h200 | train round 1 (29,343 rows, 5,703.8 s), then both multi-object tests | 9.9 | 112 | first test 169, second test 163 of 300; about 9.34 dollars |

The participant read 19.59 dollars left on the account at about 19:13 UTC, while `s1c` was running. Cost: not read; estimates are running minutes at the listed price (h200 5.00, a100-large 2.50 dollars an hour).
