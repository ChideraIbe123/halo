# Modal log

Track: modal. One entry per Modal run, failed and cancelled ones included. Workspace: `chideraibe123`.

## Running total

| Runs | GPU hours | CPU hours | Dollars spent |
|---|---|---|---|
| 15 | about 1.0 H200 (estimate from wall time) | about 1 core-hour (estimate) | about 4.70 (estimate, not read from the dashboard) |

Credit: 30 dollars available, 200 pending, possibly 200 more from a teammate (participant's figures, 2026-12-01).
Workspace spend limit: 0, so jobs stop when credits run out.

## Entries

### 2026-12-01, `hello-halo` (backfilled)

- Started by: the participant, before this log existed. Exact time not recorded.
- Script and command: `hello_modal.py` in the parent folder of the repo (not committed). Command not recorded;
  the script has a `local_entrypoint`, so it was presumably `modal run hello_modal.py`.
- Purpose: check that the Modal CLI is installed and authenticated.
- Hardware: one default CPU container, one worker.
- Duration, jobs, throughput: one remote call. Duration not recorded.
- Cost: negligible per the participant. Balance after: not recorded.
- App: `hello-halo`. Run link not recorded.
- Result: printed "Modal works". No outputs saved.
- Problems: none reported.
- Setup facts: Modal client 1.7.0 in `~/Documents/Halo-Competition/.venv` (Python 3.14), seen on disk 2026-12-01.

### 2026-12-01, 20:47 to 20:56 CST, `gemma-base-pilot-v0`, weight download

- Started by: Claude Code, on the participant's go.
- Command: `modal run scenespec/cloud/gemma_infer.py::download`.
- Purpose: fetch `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` (51.6 GB)
  into the volume `halo-runs`, so the GPU container does not pay for the download.
- Hardware: one CPU container, 4 cores. No GPU.
- Duration: about 8.5 minutes of wall time including the image pull; the download itself took 4 min 19 s.
- Cost: not read from the dashboard. Estimate: a few cents.
- App: https://modal.com/apps/chideraibe123/main/ap-vq6nMQqP7avz0d66rBiTGe
- Result: weights in the volume under `/mnt/halo/hf`.
- Setup done first: Modal secret `huggingface-secret` created from the participant's token. The model turned out
  not to be gated (`gated: false` from the HuggingFace API), so the judges can download it without a token.
- Problems: none.

### 2026-12-01, 20:56 to 21:01 CST, `gemma-base-pilot-v0`, base Gemma inference

- Started by: Claude Code, on the participant's go (hard cap 3.50 dollars; the function's timeout is 40 minutes).
- Command: `modal run scenespec/cloud/gemma_infer.py --tasks scenespec/data/pilot_v0.jsonl --out
  scenespec/results/gemma_base_pilot_v0_outputs.json`.
- Purpose: inference. Base Gemma on the 20 pilot tasks: one greedy answer and 5 samples each.
- Hardware: one NVIDIA H200 (150.1 GB reported by the driver), one container, one worker.
  Image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Duration: 283.6 s inside the function. Load 38.6 s, generation 244.7 s, 14,236 new tokens (about 58 tokens per
  second). About 5 minutes of wall time in all.
- GPU memory: 51.6 GB allocated after load, 52.9 GB peak allocated, 53.0 GB peak reserved.
- Cost: not read from the dashboard. Estimate: about 0.40 dollars, from 5 minutes at roughly 4.50 to 5 dollars an
  hour. Balance after: not read.
- App: https://modal.com/apps/chideraibe123/main/ap-HlcZUmGC4KArkvuRWVIrYc
- Result: `scenespec/results/gemma_base_pilot_v0_outputs.json`. Scores are in GEMMA_LOG.md.
- Problems: none. The script ran on the first try. The client printed "Timed out waiting for final app logs" after
  the result had been written.

### 2026-12-01, 21:37 to 21:39 CST, `gemma-sft-smoke-v0`, SFT smoke test

- Started by: Claude Code, on the participant's go (hard cap 2.50 dollars; the function's timeout is 30 minutes).
- Command: `modal run scenespec/cloud/gemma_sft_smoke.py --data scenespec/data/sft_smoke_v0.jsonl --out
  scenespec/results/gemma_sft_smoke_v0.json`.
- Purpose: training smoke test. Does Halo SFT with attention LoRA run for Gemma 4 26B-A4B on one H200, and what
  does it cost in memory and time? Nothing was saved.
- Hardware: one H200, one container. Image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with `whitehalo==1.3.0`.
- Duration: 2 min 20 s of wall time. 112.9 s inside `wh.sft` (model load included). The 50 training steps took
  26.3 s.
- Throughput: 0.53 s per step on average over the 50 steps at batch 4; about 0.30 s per step once warm (3.3 steps
  per second in the last 20 steps).
- GPU memory: 55.9 GB peak used, read from `nvidia-smi` every 2 s.
- Cost: not read from the dashboard. Estimate: about 0.20 dollars.
- App: https://modal.com/apps/chideraibe123/main/ap-3HdNfLk4ZttmEe4lDL5QtD
- Result: return code 0. `scenespec/results/gemma_sft_smoke_v0.json` and the full log
  `scenespec/results/gemma_sft_smoke_v0.log.txt`.
- Problems: none. It ran on the first try.

### 2026-12-01, 21:49 to 22:01 CST, `mujoco-bootstrap-check-v0`, first attempt (failed, stopped)

- Started by: Claude Code. Command: `modal run scenespec/cloud/bootstrap_check.py`.
- Purpose: checking. Can the full checker run in the stock Halo image with no install step?
- Hardware: CPU container, 2 cores. No GPU.
- Result: failed before any of our code ran. The script computed the repo path from `__file__` at import time,
  which does not exist at that depth inside the container (`IndexError`). Modal restarted the container in a
  loop. The local client was killed at 22:00, but the app only stopped when `modal app stop -y` was run at
  22:01:30, about 12 minutes after it started.
- Cost: not read. Estimate: a few cents of CPU.
- App: `ap-krgukEojM6v95aKbwyxFB0`.
- Fix: the path is now chosen with `modal.is_local()`.

### 2026-12-01, 22:00 to 22:01 CST, `mujoco-bootstrap-check-v0`, second attempt

- Started by: Claude Code. Same command.
- Hardware: one CPU container, 2 cores, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with nothing
  installed. Our `scenespec/` folder is copied in, as a clean checkout would have it.
- Duration: 16 s of wall time. MuJoCo bootstrap 1.8 s, Menagerie download 2.1 s, checker stages 1 to 3 on one
  scene 0.28 s.
- Cost: not read. Estimate: under one cent.
- Result: works. `scenespec/results/mujoco_bootstrap_check_v0.json`. Details in DECISIONS.md.
- Problems: none on this attempt.

### 2026-12-01, 22:18 CST, `mujoco-bootstrap-check-v0`, scorer end to end

- Started by: Claude Code. Estimate given before the run: about 30 s of CPU, under one cent.
- Command: `modal run scenespec/cloud/bootstrap_check.py`. Two functions, 2 CPU cores each, on the stock image:
  the bootstrap parts, and the scorer as one command with `--bootstrap_mujoco`.
- Duration: 17 s of wall time. Scorer command 6.9 s, of which the MuJoCo bootstrap 2.1 s.
- Cost: not read. Estimate: under one cent.
- Result: both worked. Scorer: 14 scored, stage 2: 3, stage 3: 3, `stage3_note: bootstrapped mujoco 3.17.0`.
  `scenespec/results/mujoco_bootstrap_check_v0.json`.
- Guards now in every Modal script: `retries=0`, a function timeout, and a client-side deadline.
- Problems: none.

### 2026-12-01 to 12-02, eight H200 runs for the dev-set measurement, the SFT run and the tuned model

All started by Claude Code under the participant's standing go (step 1; then the gate passed, so steps 2 to 4 of
the plan with caps of 3 dollars for training and 3 dollars for scoring). One H200 each, image
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Costs are estimates from wall time at about 4.50 dollars an hour;
none was read from the dashboard. Estimates given before each run were in the same range.

| Time (CST) | Run | Script and purpose | Wall time | Inside the function | Estimated cost |
|---|---|---|---|---|---|
| 22:56 to 23:06 | `gemma-infer-v0`, base, dev set | `gemma_infer.py --tasks dev_v0.jsonl`; inference, 182 tasks, 1 greedy + 5 samples, batch 8 | 10.4 min | 453 s: load 42 s, generate 411 s, 128,934 new tokens (314 per s), peak 61.7 GB | 0.80 |
| 23:08 to 23:10 | `gemma-sft-precheck-v1` | `gemma_sft.py --data sft_smoke_v1.jsonl --epochs 1`; training, 163 rows, save check | 2.3 min | 120 s, 41 steps, peak 56.0 GB | 0.17 |
| 23:11 to 23:13 | adapter reload, training-style prompt | `gemma_infer.py --limit 8 --adapter ... --prompt-style training` | about 1.5 min | 66 s | 0.12 |
| 23:13 to 23:15 | adapter reload, thinking-off prompt | same with `--prompt-style thinking_off` | about 1.5 min | 66 s | 0.12 |
| 23:28 to 23:37 | `gemma-sft-v1` | `gemma_sft.py --data sft_v1.jsonl --name gemma-sft-v1 --epochs 3`; training, 1,610 rows | 8.6 min | 496 s: 1,209 steps in 397 s (0.33 s per step), peak 56.0 GB | 0.65 |
| 23:28 to 23:37 | base, dev set, training-style prompt | `gemma_infer.py --tasks dev_v0.jsonl --prompt-style training` | 8.7 min | 496 s | 0.66 |
| 23:37 to 23:47 | tuned, dev set, training-style prompt | `gemma_infer.py ... --adapter /mnt/halo/checkpoints/gemma-sft-v1/checkpoint-1209 --prompt-style training` | 9.4 min | 545 s: generate 511 s, peak 61.8 GB | 0.71 |
| 23:47 to 23:57 | tuned, dev set, thinking-off prompt | same with `--prompt-style thinking_off` | 9.7 min | not recorded here; see the outputs file | 0.73 |

- Results and outputs: `scenespec/results/gemma_*dev_v0_outputs.json`, `gemma_sft_v1.json`, `gemma_sft_v1.log.txt`,
  `gemma_sft_precheck_v1.json`. The adapter is in the volume `halo-runs` at
  `/mnt/halo/checkpoints/gemma-sft-v1/checkpoint-1209` (not on HuggingFace).
- Apps, in table order: `ap-4I9UIhhYHpqjFYDLSxYI7Y`, `ap-MnRwikMPPsLQbdRyrw7xW1`, `ap-zDFkblkRWikPQKyvn6DDTk`,
  `ap-0NK1bTeZsYYFzCJZcrd7SR`, `ap-QfGslI6desRNzMoKEddL1h` (the SFT run), `ap-HkzOH4f3YNAX9lg0py3ELx`,
  `ap-rEgxn0663eIVPIR8Nh7E7c`, `ap-dOAd2MuuGg0AC6RHylVOnV`. Each is at
  `https://modal.com/apps/chideraibe123/main/<id>`.
- Against the caps: training (pre-check plus run) about 1.05 of 3 dollars; scoring the tuned model (two prompt
  styles) plus the like-for-like base run about 2.10 of 3 dollars.
- Problems: none failed. Batching 8 prompts made generation about five times faster than the pilot run.
