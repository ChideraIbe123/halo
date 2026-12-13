# Modal log

Track: modal. One entry per Modal run, failed and cancelled ones included. Workspace: `chideraibe123`.

## Running total

| Runs | GPU hours | CPU hours | Dollars spent |
|---|---|---|---|
| 55 | about 5.1 H200 (estimate from time inside the functions) | about 10 core-hours (estimate) | 26.57 read from the dashboard at 17:28 CST on 2026-12-02; about 28.05 after the sampling run (estimate) |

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

### 2026-12-02, 00:01 to 00:39 CST, `gemma-infer-v0`, few-shot baseline (four attempts)

- Started by: Claude Code, on the participant's go (cap 3 dollars). Estimate given before: about 1 to 1.5 dollars.
- Command: `modal run scenespec/cloud/gemma_infer.py --tasks scenespec/data/dev_v0.jsonl --fewshot
  scenespec/data/fewshot_v0.jsonl [--batch-size 4] --out scenespec/results/gemma_base_fewshot_dev_v0_outputs.json`.
- Purpose: inference. Base Gemma with the checker's rules and 5 verified training examples in the prompt, 182
  dev tasks, 1 greedy + 5 samples. One H200.
- Attempts:
  1. 00:01, stopped by hand after about 2 minutes: the five examples did not include a long thin object stood on
     end. Replaced one example and restarted. App `ap-SWHhnldspz1aiozzu9I9dL`.
  2. 00:03 to 00:05, failed: CUDA out of memory at batch 8 (40 sampled sequences of about 3,000 prompt tokens;
     122 GB allocated). Fix: batch 4.
  3. 00:06 to 00:12, failed on our side: the Mac lost name resolution and the Modal client disconnected, which
     stopped the run.
  4. 00:22 to 00:39, succeeded: 980 s inside the function, generation 949 s, 132,178 new tokens, peak 105.0 GB
     allocated.
- Cost: not read. Estimate: about 1.95 dollars for the four attempts together (about 26 minutes of H200).
- Result: `scenespec/results/gemma_base_fewshot_dev_v0_outputs.json`. Scores in GEMMA_LOG.md.

### 2026-12-02, 00:01 CST, `hf-backup` (CPU)

- Started by: Claude Code, on the participant's instruction to back up now. Estimate before: under one cent.
- Command: `modal run scenespec/cloud/hf_backup.py --adapter /mnt/halo/checkpoints/gemma-sft-v1/checkpoint-1209
  --model-repo scenespec-gemma4-26b-a4b-lora-v1 --dataset-repo scenespec-sft-v1 --data sft_v1.jsonl,sft_v1_verified.jsonl ...`.
- Hardware: one CPU container, 2 cores. About 1.5 minutes.
- Result: both repos created **private**. Model `Chidera123/scenespec-gemma4-26b-a4b-lora-v1` at commit
  `9b593c07030b580e95bf859e73e3bb42e3cd380f`; dataset `Chidera123/scenespec-sft-v1` at commit
  `a50441630463ba220dbc0f3568d6e61416f8ae6f`. Record: `scenespec/results/gemma_sft_v1_backup.json`.

### 2026-12-02, 00:25 to 00:45 CST, `scenespec-check-cpu`, stage 4 rescoring (parallel CPU checks)

- Started by: Claude Code, on the participant's go (cap 4 dollars). Estimate before: under 1 dollar.
- Script: `scenespec/cloud/check_cpu.py`. Each container is the stock Halo image with the checkout copied in and
  MuJoCo from the hash-pinned bootstrap; 2 CPU cores, up to 60 containers, chunks of 20 tasks. No model is called.
- Three runs:
  1. `main --tasks dev_v0.jsonl --jobs stage4_jobs_dev_v0.json`: 10 methods x 182 tasks (100 chunks), all four
     stages. 84 s of wall time.
  2. `verify --tasks train_v1.jsonl --outputs teacher_gpt-6.2-sol_train_v1_outputs.json`: 10,075 teacher answers
     over 2,015 tasks (101 chunks). 128 s of wall time. 7,349 answers reach stage 4 and 7,054 pass it.
  3. `main` again for the 3 few-shot jobs (30 chunks). About 1 minute.
- Throughput: about 10,000 answers checked in about 2 minutes of wall time in run 2, so roughly 80 answers per
  second across the containers.
- Cost: not read. Estimate: well under 1 dollar for all three (a few CPU core-hours).
- Results: `scenespec/results/dev_v0_s4_*.json`, `teacher_gpt-6.2-sol_train_v1_stage4.json`.
- Problems: none. The client prints a harmless "asynchronous generator is already running" message on exit.

### 2026-12-02, 00:53 to 02:01 CST, strict rebuild: proposers, training v2, dev scoring

All started by Claude Code on the participant's go (caps for these steps: 12 dollars of GPU, 3 dollars of CPU).
An estimate was given before each batch. Costs are estimates from wall time, not dashboard readings.

GPU runs, one H200 each, all launched with `modal run --detach ... --no-wait`; each function writes its result to
the volume under `results/` and it is collected with `modal volume get`:

| Time (CST) | Script and purpose | Tasks | Inside the function | Estimated cost |
|---|---|---|---|---|
| 00:55 to 01:13 | `gemma_infer.py --fewshot fewshot_v1.jsonl --batch-size 4`, base Gemma few-shot on the dev set | 182 | 1,004 s, 130,670 new tokens, peak 104.8 GB | 1.35 |
| 00:55 to 01:10 | same, on training tasks (part 0) | 140 | 741 s, 100,558 tokens | 1.05 |
| 00:56 to 01:10 | same, on training tasks (part 140) | 140 | 746 s, 100,581 tokens | 1.05 |
| 00:56 to 01:14 | `gemma_infer.py --adapter gemma-sft-v1 --batch-size 8`, tuned v1 on training tasks (part 0) | 350 | 1,012 s, 259,778 tokens, peak 61.9 GB | 1.40 |
| 00:56 to 01:14 | same (part 350) | 350 | 1,008 s, 258,885 tokens | 1.40 |
| 01:36 to 01:51 | `gemma_sft.py --data sft_v2.jsonl --name gemma-sft-v2 --epochs 2`, training | 5,065 rows | 869 s, 2,534 steps, peak 56.0 GB | 1.15 |
| 01:51 to 02:01 | `gemma_infer.py --adapter gemma-sft-v2`, tuned v2 on the dev set | 182 | 543 s, 134,672 tokens | 0.75 |

- GPU total for these steps: about 8.15 dollars of the 12 dollar cap. The first batch came to about 6.25 against
  an estimate of 5.90.
- Apps: `ap-NNY7TJkCkUVigybi50oIqI`, `ap-xkODoZtQcs0v3ITSlrMAlw`, `ap-qUnZhbQqszLgUqgQDDrv4C`,
  `ap-zzBgM4oHK1ITPS9HtIeE4G`, `ap-MpVavJQYGnU5zU6QAaOUZp`, `ap-q6N5Ty2R4kacxB5htYal7r`, `ap-fvxNpOt7rIflYDzN7wI4X3`.

CPU runs (`scenespec/cloud/check_cpu.py::verify`, 2 cores per container, up to 60 containers, about 2 minutes
each): saved teacher answers under the strict checker (10,075 answers, run twice because the first run predated
the stage 4 verdict field), few-shot Gemma proposals (1,680), tuned v1 proposals (4,200), re-asked teacher
answers (3,800). About 29,800 answers checked through stage 4 in all. Estimated cost well under 1 dollar of the
3 dollar cap.

- Problems: none on Modal. Detached launches meant nothing depended on the Mac's connection.

### 2026-12-02, 09:30 CST, `hf-backup` for v2 (CPU)

- Started by: Claude Code, on the participant's instruction. Estimate before: under one cent.
- Command: `modal run scenespec/cloud/hf_backup.py --adapter /mnt/halo/checkpoints/gemma-sft-v2/checkpoint-2534
  --model-repo scenespec-gemma4-26b-a4b-lora-v2 --dataset-repo scenespec-sft-v2
  --data sft_v2.jsonl,sft_v2_verified.jsonl,proposers_v2.json ...`.
- Hardware: one CPU container, 2 cores. 2 minutes 40 seconds of wall time including the image start.
- Result: both repos **private**. Model `Chidera123/scenespec-gemma4-26b-a4b-lora-v2` at commit
  `887f1d21a2fbc6ec29e51f81bf520b1cff690f3d`; dataset `Chidera123/scenespec-sft-v2` at commit
  `d66544d8d270869879e96ecfbc963774b75d39c3`, with the proposer and checked stages of every row.
  Record: `scenespec/results/gemma_sft_v2_backup.json`.
- Cost: not read. Estimate: under one cent.
- The dev rescore of the same morning ran on the Mac, not on Modal: 18 jobs, about 5 minutes, no cost.

### 2026-12-02, 10:46 to 10:52 CST, `scenespec-eval-gpu`: the eval command, live (2 x H200)

- Started by: Claude Code, on the participant's go (cap 1.50 dollars). Estimate before: 0.80 dollars.
- Script: `scenespec/cloud/eval_gpu.py`, detached, 20-minute timeout, no retries. It runs
  `python -m scenespec.eval --data scenespec/data/dev_v0.jsonl --seed 0 --bootstrap_mujoco [--adapter ...]` in the
  stock Halo image with nothing installed, `HF_HUB_OFFLINE=1`, the base model from the volume's cache.
- Hardware: one H200 per run, two runs side by side.
- Wall time inside the function: base 216.7 s, tuned v2 277.1 s. MuJoCo bootstrap 1.3 to 1.4 s.
- Result: base 29.7 percent, tuned v2 73.1 percent, stages 1 to 3. Both equal the saved-answer scores; all 182
  answers of each run are text-identical to the saved ones.
- Cost: not read. Estimate: about 0.75 dollars (494 s of H200 in the functions plus container start).
- Problems: none.

### Running tally (estimates, not dashboard readings)

- Balance read by the participant at 10:00 CST on 2026-12-02: 13.19 dollars. The 200-dollar credit has not landed.
- Since then: eval command test, about 0.75 by my estimate. The participant read 12.23 dollars at 11:30 CST, so
  the two eval runs and their container starts cost about 0.96 dollars. No Modal run since.
- Balance to use for the next go: 12.23 dollars.
- Rule until the credit lands: MuJoCo checks run on the Mac, and any run that would leave less than 3 dollars
  needs the participant's go first.

### 2026-12-02, 13:24 to 13:30 CST, `scenespec-eval-gpu` on the merge-test branch (2 x H200)

- Started by: Claude Code, on the participant's instruction (cap 1.20 dollars). Estimate before: 0.96 dollars.
- Same command and setup as the 10:46 run, from a branch with the organizers' `competition` tip merged in.
- Wall time inside the function: base 200.4 s, tuned v2 277.3 s.
- Result: base 29.7 percent, tuned v2 73.1 percent; all 182 answers of each run identical to the earlier runs.
- Cost: not read. Estimate: about 0.95 dollars, from the 0.96 the first pair cost by the participant's balance.
- Running tally: 12.23 dollars read at 11:30 CST, minus about 0.95. Estimated balance about 11.28 dollars.

### 2026-12-02, 15:24 to 15:38 CST, `gemma-infer-v0`: two proposers for the new training names (2 x H200)

- Started by: Claude Code, on the participant's go (cap 2.50 dollars). Estimate before: 1.85 dollars.
- Script: `scenespec/cloud/gemma_infer.py`, detached, results to the volume. 181 tasks with no teacher pass.
  1. Few-shot base Gemma, strict examples, batch 4, 1 greedy and 3 sampled answers: 752.8 s in the function
     (generation 716.6 s), peak 83.5 GB allocated.
  2. Tuned v2 adapter, batch 8, 1 greedy and 5 sampled answers: 543.1 s (generation 509.3 s), peak 61.9 GB.
- Result: few-shot gave 20 tasks a pass, tuned v2 gave 49. Checked on the Mac, not on Modal.
- Cost: not read. Estimate: about 2.60 dollars, from 1,296 s of H200 at the rate the eval runs cost by the
  participant's balance (0.96 dollars for 478 s). That is above my 1.85 estimate and probably just above the
  2.50 cap: the tuned run took 543 s where I allowed about 300. The dashboard will say.
- Running tally: about 11.28 dollars before this run, about 8.70 after. Estimates.

### 2026-12-02, 15:40 to 16:20 CST: render check, training v3, scoring, backup

- Balance read by the participant at 15:40 CST: 20.78 dollars used of 30, so 9.22 left.
- All started by Claude Code on the participant's go. Costs below are estimates at 0.002 dollars per H200 second
  in the function, the rate the eval runs cost by the participant's balance, plus container starts.
  1. `scenespec-render-check` (CPU, 4 cores, about 2 minutes): estimate before under 0.05; estimate after 0.03.
  2. `gemma-sft` v3 (one H200, detached, 45-minute timeout): estimate before 1.75, cap 2.20. 846.0 s in the
     function. Estimate after: about 1.80.
  3. `gemma-infer-v0`, tuned v3 on dev plus the second dev set (257 tasks, 1 greedy and 1 sampled answer):
     estimate before 0.60, cap 1.10. 650.8 s (generation 607.6 s). Estimate after: about 1.35. That is over the
     cap: I expected about 300 s and did not allow for the sampled answer doubling the generation.
  4. `gemma-infer-v0`, tuned v2 on the second dev set (75 tasks): 204.0 s. Few-shot base Gemma, earlier
     examples, on the second dev set: 310.2 s. Estimate before 0.95 together, cap 1.10. Estimate after: about 1.10.
  5. `hf-backup` for v3 (CPU): about 0.01.
- Estimated total about 4.30 dollars. Estimated balance about 4.90 dollars. The dashboard is the truth.
- Problems: the scoring estimate in item 3 was wrong by more than a factor of two.

### 2026-12-02, 16:38 to 16:41 CST, `gemma-infer-v0`: size hints from base Gemma (one H200)

- Balance read by the participant at 16:20 CST: 24.02 dollars used of 30, so 5.98 left. My tally had said about
  4.90, so the afternoon cost about 1.10 less than I estimated.
- Started by: Claude Code, on the participant's go (cap 0.60 dollars). Estimate before: 0.42 dollars.
- 307 hint prompts, base model, one greedy answer of at most 40 tokens, batch 16, no sampled answers. Detached.
- Wall time inside the function: 61.4 s (generation 23.4 s). The model loaded from a warm volume cache.
- Cost: not read. Estimate: about 0.20 dollars. Estimated balance about 5.80 dollars.
- Result: `scenespec/results/gemma_base_hints_v0.json`. Analysis in GEMMA_LOG.md.

### 2026-12-02, 16:48 to 17:14 CST: v4, the two-pass size-hint run (cap 3.50 dollars for all of it)

- Started by Claude Code on the participant's go; the 3-dollar line was lifted for this run. Estimates at 0.002
  dollars per H200 second in the function plus container starts; none is a dashboard reading.
  1. `gemma-infer-v0`, revised hint question on the 307 check tasks: 60.7 s. Estimate before 0.20 (cap 0.25),
     after about 0.18.
  2. `gemma-infer-v0`, hints for 1,718 training tasks and 257 dev tasks: 134.9 s. Estimate before 0.45, after
     about 0.33.
  3. `gemma-sft` v4, 4,316 rows, 2 epochs: 757.1 s, peak 56,278 MiB. Estimate before 1.80, after about 1.60.
  4. `scenespec-eval-gpu`, v4 two-pass on 257 tasks: 402.8 s. Estimate before 0.65, after about 0.85.
  5. `hf-backup` for v4 (CPU): about 0.01.
- Estimated total about 2.97 dollars, under the 3.50 cap. Estimated balance about 2.80 dollars from the 5.98 read
  at 16:20 minus the 0.20 for the first hint run. The dashboard is the truth.
- Problems: none. All runs detached, results collected from the volume.

### 2026-12-02, about 17:35 to 17:48 CST, `gemma-infer-v0`: v3 with 5 sampled answers (one H200)

- Balance read by the participant at 17:28 CST: 26.57 dollars used of 30, so 3.43 left. The v4 round therefore
  cost about 2.55, less than my 2.97 estimate.
- Started by: Claude Code, on the participant's go (cap 2.00 dollars). Estimate before: 1.55 dollars.
- 257 tasks, v3 adapter, 1 greedy and 5 sampled answers, batch 8, detached, function timeout 900 s so the run
  could not pass the cap (`--timeout-s`, new).
- Wall time inside the function: 727.0 s (generation 691.6 s).
- Cost: not read. Estimate: about 1.48 dollars. Estimated balance about 1.95 dollars.
- Result: `scenespec/results/gemma_sft_v3_dev_v0_plus_dev2_samples5_outputs.json`. Filter, picks and scoring ran
  on the Mac.

### 2026-12-04, evening: first jobs on the 200 dollar credit (app `gpu-job`, `scenespec/cloud/modal_job.py`)

- Balance read by the participant: 202.23 dollars; spend limit 0. `modal billing summary` before the first job:
  27.77 dollars of ephemeral apps this month (230 minus 27.77 is 202.23). Cap for the block: 25 dollars.
- Adapters `run-aj` (v11 seed 0) and `run-ak` (v11 seed 1) copied from the private Hugging Face bucket to the
  volume (`/adapters/`), 88 MB each. Base model from the volume's cache, revision 4d7ae498, Hub switched off.
  Stock Halo image `hopper-1.3.0`, same as the Hugging Face jobs. The staged checkout holds no test, fresh or
  held-out file.
- Job 1, `m_parity`, one H200: the eval command with `--self_splice` on the 257 dev tasks, v11 seed 0, seed 0,
  batch 8. Estimate before: 1.00 dollar. 573.5 s in the function (load 50.2, answers 302.5, reduced-strength pass
  168.4, scoring and check about 38). Billing after: 28.88, so 1.11 dollars.
  Result: adapter alone 194, **self-splice 203 of 257; expected 204.** Work on set A stopped as the rule says.
- Job 2, `m_same`, one H200, diagnostic: the script that made the saved answers (`scenespec.infer_plain`, all 257
  tasks, strengths 1 and 0.5, batch 8). Estimate before: 1.15 dollars. 515.7 s. Billing after: 29.60, so 0.72
  dollars (the summary may lag).
  Result: at strength 0.5 all 257 answers are identical to the Hugging Face ones; at full strength 256 are, and
  one differs (`dev2_v0_zucchini_04`). Scored: alone 194, self-splice 204, on both platforms.
- Spend so far in this block: 1.83 dollars by the billing summary. Balance by the same reading: about 200.40.

### 2026-12-04, night: dev donor vote and set A (app `gpu-job`, one H200 each, run side by side)

- Billing summary before: 29.64 (balance about 200.36). Cap for the block: 35 dollars.
- `m_dev_dv`: the eval command with `--self_splice --donor_vote`, 257 dev tasks, v11 seed 0. Estimate 3.45
  dollars. 2,138.9 s (load 39, answers 301, strength 0.5 pass 173, few-shot 291, direct 8, thinking 1,256,
  scoring and checks about 60). Result: 194, 203, 213.
- `m_a_s0`: `scenespec.save_answers` on set A, base model plain, then v11 seed 0 with the donor-vote path.
  Estimate 4.30 dollars. 1,913.4 s (thinking 791 s). No reference file was on the machine.
- `m_a_s1`: `scenespec.save_answers` on set A, v11 seed 1 at 1.0 and 0.5. Estimate 0.75 dollars. 643.0 s.
- Billing summary after: 36.84, so 7.20 dollars for the three jobs (estimate 8.50). Balance about 193.16.

### 2026-12-04, night: clean-branch rerun (app `gpu-job`, one H200)

- First launch (17:46 CST) never started: the job script attached the token secret only when `JOB_ONLINE=1` was
  set, the container did not see that variable, and Modal refused to start the function ("Function has 2
  dependencies but container got 3 object ids"). It retried for an hour without a GPU; the billing summary moved
  from 36.57 to 36.63. App stopped by hand. Fix: the secret is always attached.
- `m_clean`, from a fresh clone of `submission-rehearsal` at 6ba3edb0 (cut at work bee894fd): the judged command
  in its dev form, `--adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote`, the adapter
  downloaded from the private checkpoint repo. Estimate 3.30 dollars. 2,103.0 s. Billing 36.63 to 39.90: 3.27.
  Result: alone 194, self-splice 203, donor vote 213, the same as `m_dev_dv`. Against that run 1 of 257
  full-strength answers differs and no donor answer differs; no count changes.
- Spend in the night block so far: 10.26 dollars (29.64 to 39.90). Balance about 190.10.

### 2026-12-04, night: second-model trial (app `gpu-job-b`, one H100, `scenespec/trial/modal_trial.py`)

- Model `mistralai/Ministral-3-8B-Instruct-2512-BF16` (not gated, Apache 2.0, 35.7 GB, revision fb3313d2). GPU
  choice: H100 at 4.29 dollars an hour, the cheapest type the stock Hopper image is built for.
- `t_smoke`: smoke job (20 training steps, then 8 dev answers with the strength check). Estimate 0.70 dollars.
  Failed after 0.6 s, before the model was touched: `OSError: Read-only file system: '/__modal/.debug_shell/tmp'`
  when whitehalo wrote its staged config. Failed attempt 1.
- `t_smoke2`: the same with `TMPDIR` set to a writable folder. Failed the same way after 0.5 s. Failed attempt 2.
- Cause, read from the whitehalo 1.3.0 source after the second failure (no GPU): the launcher stages its config
  under its scratch volume; with `HALO_SCRATCH` unset it picks the largest non-root mount over 20 GB by `findmnt`,
  which on Modal is the read-only `/__modal/.debug_shell`. The Hugging Face jobs set `HALO_SCRATCH=/tmp/halo`;
  the trial script set `HALO_DATA_ROOT` only. Fix not yet run: add `HALO_SCRATCH` to the image environment.
- **Stopped by the time box (two failed GPU attempts).** Cost of both: under 0.25 dollars by the billing summary
  (about 1 s of function time plus two container starts). No model was downloaded, nothing trained, no number.
- Billing summary at the end of the block: 39.74 dollars of ephemeral apps (readings in the last hour moved between
  39.66 and 40.12). Night block: about 10.10 dollars against a cap of 35. Balance about 190.26.

### 2026-12-05: second-model trial, third attempt; neighbors donor

Billing summary before the block: 39.71 dollars of ephemeral apps (balance about 190.29). Cap for the block: 20.

| Job | App, GPU | What | Estimate | Seconds | Result |
|---|---|---|---|---|---|
| `t_smoke3` | `gpu-job-b`, H100 | Ministral 3 8B: 20 training steps, 8 dev answers, strength check; `HALO_SCRATCH=/tmp/halo` set | 0.70 | 260.5 | return code 0; 136 LoRA layers scaled, 8 of 8 answers at 0.5 differ from 1.0 |
| `t_full` | `gpu-job-b`, H100 | training on the v3u scene rows (7,767 rows, 2 epochs, 3,884 steps, seed 0), then 257 dev answers in four versions | 3.60 | 2,847.4 | return code 0; training 2,195 s; adapter on the volume at `/adapters/run-t1` |
| `m_near` | `gpu-job`, H200 | neighbors donor on the 157 dev unseen-name tasks and the 210 set A tasks; import check for vllm | 0.60 | 120.5 | return code 0; no vllm, no sglang in the image |

Billing summary after: 44.09 dollars. This block: 4.38 dollars against a cap of 20. Balance about 185.91.

### 2026-12-06: retrain rehearsal; base Gemma and ours on the 1,000 generated items (app `gpu-job`, one H200 each)

Billing summary before the block: 43.86 dollars of ephemeral apps (the December 5 reading was 44.09; the summary
is read as it stands today). Balance about 186.14. Cap for the block: 90. Every job from a fresh clone of the
clean branch `submission-rehearsal`.

| Job | What | Estimate | Seconds | Result |
|---|---|---|---|---|
| `m_re`, first launch | the training command as in the manifest, then the eval on dev | 5.80 | 33.5 | return code 1 before training: Halo refuses an output folder that is not empty, and the script had put its config and scratch folder inside it. Fixed (fad1bbb2), clean branch rebuilt (621b63f7) |
| `m_re` | the same | 5.80 | about 3,640 | training 1,453.3 s through `python scripts/training/sft.py` (the stock image has no whitehalo); dev 257: alone 195, self-splice 203, donor vote 212 (eval 2,138 s) |
| `m_gen_base` | `make_items --n 1000 --seed 20261206`, then the eval with no adapter | 1.80 | 824.3 | 168 of 1,000 (seen 120, unseen 48) |
| `m_gen_ours` | the same items, the eval with `--adapter Chidera123/gemma4-26b-a4b-lora-main --self_splice --donor_vote` | 8.60 to 11.90 | about 8,290 | alone 634, self-splice 647, donor vote 653 of 1,000; thinking answers 5,834 s of 8,235 s |

Billing summary after: 62.74 dollars. These jobs: 18.88 dollars (estimate 16 to 20). Balance about 167.26.

### 2026-12-06: scenes at scale (app `gpu-job`, three H200 jobs; app `cpu-check`)

Billing summary before: 62.53 dollars. Estimate 14 to 22 dollars for the GPU jobs, under 1 for the CPU checks; stop line 40.

| Job | What | Seconds | Result |
|---|---|---|---|
| `m_sc0`, `m_sc1`, `m_sc2` | the eval command with `--fast_donors --batch_size 16 --vote_fewshot_batch_size 8` on 2,000 task sentences each | 3,092.5, 2,970.5, 3,286.4 | 6,000 answers; 2.60 H200 hours |
| `cpu-check` | stage 1, the stage 2 checks without a size reference, stage 3 and stage 4 on 6,000 scenes, 240 chunks, up to 60 containers of 2 cores | 115 wall | 5,826 verified; 5,383 of 5,482 judged pass stage 4 |

Cost: about 13.80 dollars for the GPU jobs at today's billed rate (0.001476 dollars a second) and about 0.40 for the
CPU checks: 14.20. The billing summary is shared with the second-model jobs running at the same time, so this
figure is from the jobs' own seconds.

### 2026-12-06: second-model preparation (app `gpu-job-b`, one H100; stop line 25 dollars)

- t_rb (gpu-job-b, H100): base Ministral answers to the 1,200 replay prompts (512 new tokens) and to the four general checks (1,200 new tokens). Estimate 1,300 s, 1.55 dollars at 4.29 dollars an hour.
- t_u0, t_u1 (gpu-job-b, H100, side by side): training seeds 0 and 1 on the 7,767 v3u scene rows plus 940 Ministral replay rows (8,707 rows, 2 epochs). Estimate 2,800 s and 3.35 dollars each.
  - first launch of t_u0 and t_u1 failed after 0.7 s each (the scratch folder /tmp/halo was not created in the job script); relaunched with mkdir. Under 0.05 dollars.
  - t_rb actual: 1,275.8 s, about 1.52 dollars. Replay answers 495 s (260 of 1,200 cut at 512 tokens), MMLU and GSM8K 445 s, IFEval and tool prompts about 300 s.
- t_ev (gpu-job-b, H100): answers on dev (257) and set A (210): base plain, base few-shot v0, base direct size question, and for both seeds full strength and strength 0.5; then the four general checks for both seeds. Estimate 2,800 s, 3.35 dollars.
  - t_u0 actual: 2,238.3 s (training 2,237.1 s), about 2.67 dollars. t_u1 actual: 2,387.4 s (training 2,386.5 s), about 2.85 dollars. 8,707 examples each, none dropped by the length limit; adapters on the volume at /adapters/run-u0 and /adapters/run-u1.
  - t_ev actual: see the table in part9_table.md. Part 9 total about the sum in that table, against the cap of 25.

Jobs: `t_rb` 1,275.8 s, `t_u0` 2,238.3 s, `t_u1` 2,387.4 s, `t_ev` 3,436.5 s: 9,338 s, about 11.13 dollars at 4.29 dollars an hour.

Billing summary at the end of the block: 88.19 dollars of ephemeral apps (43.86 before the block): 44.33 dollars today against a cap of 90. Balance about 141.81.

### 2026-12-06, night (cap 65 dollars)

Billing summary before the block: 88.19 dollars of ephemeral apps.

| Job | App, GPU | What | Estimate | Seconds | Result |
|---|---|---|---|---|---|
| `m_dev_f` | `gpu-job`, H200 | the official eval command on dev (three fast donors) | 1.40 | 955.1 | alone 194, self-splice 203, donor vote 214 |
| `m_rp` | `gpu-job`, H200 | base Gemma answers to 1,500 new replay prompts, 512 new tokens, batch 16 | 1.40 | 1,787.1 | 1,301 answers kept |

Live demo (app `web-job`, H100, `scenespec/cloud/demo_web.py`):

# Part 4 (demo) estimates and actuals

- render_test (CPU, 4 cores, software rendering): under 0.05 dollars. Image build is not billed as GPU.
  - actual: 47.4 s for one picture and clip with software rendering; picture 32 KB, clip 184 KB.
- render_test_gpu (T4, EGL): about 1 minute, under 0.05 dollars.
  - actual: 10.1 s for the picture and clip with EGL on a T4.
- Endpoint on one H100 (4.29 dollars an hour as billed on Dec 5, 0.00119 a second): one cold start, about 6 requests, idle windows of 120 s: about 10 to 15 minutes of GPU, 0.70 to 1.10 dollars.
  - actual: two sessions of the H100 container (17:43 to 17:47:40 and 17:48:10 to about 17:52), about 520 s, about 0.62 dollars; six /run requests and two /ready calls.
  - cold start: about 68 s to ready (9 s container, 59.4 s load; an earlier load 46.2 s). Warm request: 17.4 to 18.4 s for a training name, 34.5 s for another name.
- Total for part 4: about 0.75 dollars of the 15 (H100 0.62, T4 and CPU tests under 0.10, image builds not billed as GPU).

| `m_clean2` | `gpu-job`, H200 | the official eval command on dev from a fresh clone of the clean branch (713ed158) | 1.35 | 957.7 | 194, 203, 214 |
| `m_v12s0`, `m_v12s1` | `gpu-job`, H200 | v12 training (3,116 and 3,284 s), then the eval on the generated items, set A and dev, then the four general checks | 13 each | 8,826.8 and 9,272.0 | rule not met; table in NOTES.md |

Second-model retry (app `gpu-job-b`, H100; stop line 12 dollars):

- Plan and budget (H100 at 4.29 dollars an hour, stop line 12): replay answers 1.20, two trainings about 3.40 to 3.60 each, eval job about 3.40 (base task answers reused from part 9's t_ev files). Total about 11.4 to 11.8.
- t_rb2 (gpu-job-b, H100): base Ministral answers to the 2,400 new replay prompts (512 new tokens). Estimate 1,010 s, 1.20 dollars.
  - t_rb2 actual: 858.1 s, about 1.02 dollars. 2,400 answers in 832 s; 552 cut at 512 tokens. Training set v2: 7,767 scene rows plus 2,788 replay rows (940 before), 10,555 rows; 849 replay rows hold a tool call.
- t_w0, t_w1 (gpu-job-b, H100, side by side): training seeds 0 and 1 on the 10,555 rows, 2 epochs. Estimate 2,900 s and 3.45 dollars each.
  - t_w0 actual: 2,824.3 s (training 2,821.2 s), about 3.37 dollars. t_w1 actual: 2,873.4 s (training 2,870.9 s), about 3.42 dollars. 10,555 examples each; adapters on the volume at /adapters/run-w0 and /adapters/run-w1. Spent so far 7.81.
- t_ev2 (gpu-job-b, H100): for both seeds, answers on dev (257) and set A (210) at full strength and strength 0.5, then the four general checks; the base model's task answers are reused from part 9 (t_ev_dev.json, t_ev_a.json). Estimate 2,800 s, 3.34 dollars; job timeout 3,400 s so the part stays under 12.
  - t_ev2 actual: stopped by hand after about 1,860 s, about 2.22 dollars. Generation ran about 25 percent slower than in part 9 (dev 315 s against 246, MMLU and GSM8K 622 s against 512, IFEval and tool prompts 527 s against 382), so the whole job would have passed its 3,400 s timeout and lost the task answers, which that version wrote only at the end. Kept: seed 0's four general checks. Lost: seed 0's dev and set A answers. Spent so far about 10.03.
  - Seed 0 general checks: MMLU 686, GSM8K 198, IFEval 112, tool calls 159 (base 692, 227, 107, 162): the rule already fails on seed 0 (GSM8K and tool use).
- t_ev3 (gpu-job-b, H100): what the remaining budget covers: dev answers for both seeds (full strength and 0.5), then MMLU and GSM8K for seed 1. Set A is dropped, and seed 1's IFEval and tool prompts are not run. Estimate 1,320 s, 1.57 dollars; timeout 1,560 s. Task files are now written after each adapter.
  - t_ev3 actual: 882.6 s, about 1.05 dollars (this node ran at the earlier speed). Spent so far about 11.08.
- t_ev4 (gpu-job-b, H100): seed 1's IFEval and tool prompts, the last general checks. Estimate 450 to 600 s, 0.54 to 0.72 dollars; timeout 720 s, so the part ends at 11.94 at most.
  - t_ev4 actual: 542.7 s, about 0.65 dollars. Part 5 total: about 11.73 dollars of the 12 (9,841 s on one H100 at 4.29 dollars an hour).

Billing summary at the end of the block: 132.34 dollars of ephemeral apps (88.19 before): 44.15 dollars against a cap of 65. Balance about 97.66.

Block of 2026-12-06 late (cap 55 dollars; balance before about 97.89 by the billing summary, 132.11 of ephemeral apps):

| Job | App, GPU | What | Estimate, dollars | Seconds | Result |
|---|---|---|---|---|---|
| `m_g8_base` | `gpu-job`, H200 | eval command on 1,000 new items (seed 20261208), base Gemma | 1.3 | 874.2 | 156 |
| `m_g8_v11` | `gpu-job`, H200 | the same with v11 seed 0, donor vote | 3.85 | 2,811.1 | 632, 653, 662 |
| `m_g8_v12` | `gpu-job`, H200 | the same with v12 seed 0, donor vote, v12 names file | 3.85 | 2,789.0 | 686, 676, 679 |
| `m_rp13` | `gpu-job`, H100 | base Gemma answers to 2,100 new replay prompts, 512 new tokens, batch 32 | 2.2 | 2,263.4 | 1,891 answers kept |
| `m_v13s0`, `m_v13s1` | `gpu-job`, H100 | v13 training (7,399.5 and 6,291.1 s), then the adapter's answers on dev and set A; stopped by a watcher when both set A files were saved (01:16) | 10.5 each (wrong: training ran at 0.19 s a row, not 0.15) | about 8,870 each | rule not met; table in NOTES.md |
| `m_clean3` | `gpu-job`, H200 | official eval command on dev from a fresh clone of the clean branch (e7b3b96c) | 1.3 | 786.6 | 192, 203, 213 |
| `m_re2` | `gpu-job`, H200 | run.command from the same clone (training 3,186.9 s), then the eval on dev | 6 | 4,056.1 | 189, 210, 221 |
| demo | `web-job`, A100 80 GB | CPU front, cap, stored examples; A100 trial; switch to v12 seed 0 | 0.40 and 0.40 | about 640 of GPU | about 0.55 dollars |

Billing summary at the end of the block: 173.76 dollars of ephemeral apps: 41.65 dollars against the cap of 55. Balance about 56.24.
2026-12-07: demo redeployed with a cap of 25 live requests a day (CPU only, no GPU start).

Block of 2026-12-07 (cap 26 dollars; at least 30 must stay; balance before about 56.24):

| Job | App, GPU | What | Estimate, dollars | Seconds | Result |
|---|---|---|---|---|---|
| `m_m1` | `gpu-job`, H200 | v1 training (5,071.9 s, 26,679 rows), then 300 test items answered by the tuned adapter (697 s), base plain (573 s), base few-shot (517 s), then the eval command on dev with the new adapter (859 s) | 9.2 (training took 5,072 s against 4,600 estimated; the answers ran slower than estimated) | 7,821.1 | about 10.84 at 4.99 dollars an hour; tuned 168, base few-shot 6 of 300 |
| policy test jobs | `cpu-job`, and `gpu-job` H100 (`p_y`, 3,067.8 s) | see the policy notes in NOTES.md | 5.2 | | about 4.7 |
| `m_gate` | `gpu-job`, H200 | promotion gates for the multi-object adapter: eval command on set A and on the 1,000 items of seed 20261208, then the four general checks | 7.4 | 4,887.3 | set A 168; items 690 (seen 452); checks 817, 290, 171, 164 |
| `m_m1b` | `gpu-job`, H100 | second multi-object test: tuned adapter and base few-shot | 1.6 | 1,211.1 | 155 and 14 of 300 |
| `m_re3` | `gpu-job`, H200 | retrain rehearsal from a fresh clone (training 5,075.3 s), eval on dev, second multi-object test | 9.9 | 6,683.2 | dev 196, 209, 223; multi-object 160 |
| `m_clean4` | `gpu-job`, H200 | judged eval command on dev from a fresh clone of the clean branch (fe85ce08) | 1.3 | about 870 | 198, 212, 220, all answers identical |
| `p_chg` and CPU | `gpu-job` H100, `cpu-job` | policy add-on: 400 changed scenes by the official model (890.7 s), then policy and controller runs | 0.9 | | about 1.12 dollars |
| demo | `web-job`, A100 | switch to the new adapter, six examples recomputed | 0.25 | about 275 of GPU | about 0.21 dollars |

Billing summary: 208.78 dollars of ephemeral apps; 35.02 dollars in the blocks of December 7 (from 173.76). Balance about 21.22.
- 2026-12-07, night, part 5. Video v7 render (app render-job): 7 scene clips on T4, 4 card and wall clips on CPU,
  assembly on CPU; then a re-render of the proof clip (title fix) and a second assembly. Estimate 0.30 to 0.45
  dollars; spent about 0.19 (Ephemeral 211.61 -> 211.80). Balance about 18.20, above the 17 floor.
- 2026-12-07, night, part 6. Video v8 render (app render-job): 5 scene clips on T4, 2 CPU clips, assembly; then a
  re-render of the problem, fix, hook and loop clips after the spatula's recorded arm run passed on Modal (the worst
  fits are now chosen from the recorded runs), and a second assembly. Estimate 0.15 to 0.25 dollars. Ephemeral
  211.81 -> 211.98. Balance above the 17 floor.
- 2026-12-07, night, part 7. Video v9 render (app render-job): 5 clips on T4 (h1, pr3, f5, of8, loop) and the
  assembly. Estimate 0.15 to 0.20 dollars. Ephemeral 211.98 -> 211.99. Balance above the 17 floor.
- 2026-12-07, night, part 8. Video v10 render (app render-job): 6 scene clips on T4 and 5 CPU clips, assembly; then a
  re-render of 7 clips after layout fixes, and a second assembly. Estimate 0.20 to 0.30 dollars per pass. Ephemeral
  212.03 -> 212.42. Balance above the 17 floor.
- 2026-12-08. Video v11 render (app render-job): 1,534 wall tiles on CPU (39 chunks), 7 scene clips on T4, the proof
  clip and assembly; then a re-render of the colour reel and a second assembly. Estimate about 0.30 dollars. Ephemeral
  212.34 -> 212.81. Balance above the 17 floor.

## 2026-12-08. The one test run

| Job | App, GPU | What | Seconds | Dollars | Result |
|---|---|---|---|---|---|
| `t1` | `gpu-job`, H200 | the judged eval command on test_v0 (300 tasks), seed 0, with the adapter, then without | 1,256.5 | about 2.01 (credits used 214.04 to 216.05) | entry 194/229 (84.7), alone 177, self-splice 184; base 79/229 (34.5) |

Started by Claude Code on the participant's go (block "Test run and cards"); estimate before: about 1,600 s, 2.20
dollars, cap 3, floor 13 for the block. Balance after: about 13.95.

## 2026-12-08. Demo v2

| Job | App, GPU | What | Seconds | Dollars | Result |
|---|---|---|---|---|---|
| story renders | `cpu-job`, CPU | 9 examples (both sides, clips), 24 gallery scenes, 1 pair; then one example again | | about 0.15 (ephemeral 214.24 -> 214.39) | `scenespec/results/demo_v2.json` |
| live measurement and tests | `web-job`, A100 80 GB | cold (no answer in 300 s, new image) and warm (55.3 s) measurement; browser tests 220, 39, 34 s | | about 0.44 (deployed 1.70 -> 2.14, lags) | both sides shown each time |

Estimate before: about 0.80, cap 1.50. Credits used 215.94 -> 216.53; balance about 13.47 (floor 12 for this block).
Live limits: 3 a day, 7 in all; worst case to December 18 about 4.84 dollars.

### 2026-12-09. Demo v2 fixes

Estimate before: about 0.25 dollars (one cold request to start the GPU, then one warm test); cap 0.50, floor 12.
Credits used before: 216.47 (balance about 13.53). Re-judging stored answers and rebuilding the Space cost nothing.
| live test | `web-job`, A100 80 GB | marker in the cup 115 s (cold), mug on the plate 62 s (warm) | | about 0.20 (credits 216.47 -> 216.67, lags) | badges match the failure text |

Live limits now 3 a day, 15 in all; worst case to December 18 about 8.15 dollars. Counters reset after the test.

### 2026-12-09. Check of the writeup's run commands

Estimate before: about 0.50 to 0.70 dollars (one H200, 6 to 8 minutes); cap 1, floor 11. Credits used before: 216.67.
| `m_fresh50` | `gpu-job`, H200 | from a fresh clone of origin work (fae333a1): make_items --n 50 --seed 20261209, then the eval command on those items with the adapter, as written in the block | 220.4 | about 0.39 (credits 216.67 -> 217.06, lags) | plain 34, self-splice 34, donor vote 34 of 50 (seen 25 of 25, unseen 9 of 25) |

Balance about 12.94. Raw printed lines: `scenespec/results/modal/m_fresh50.json`.

| `m_submit50` | `gpu-job`, H200 | 2026-12-13, from a fresh clone of `submit` (8831ab7d): make_items --n 50 --seed 20261209, the eval command on those items with the adapter, then the training command with --max_steps 1 | 314.0 | about 0.44 (cap 1) | plain 34, self-splice 34, donor vote 34 of 50; training start ok, 26,679 rows |
