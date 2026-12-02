# Modal log

Track: modal. One entry per Modal run, failed and cancelled ones included. Workspace: `chideraibe123`.

## Running total

| Runs | GPU hours | CPU hours | Dollars spent |
|---|---|---|---|
| 3 | about 0.08 H200 (estimate from wall time) | about 0.6 core-hours (estimate) | about 0.45 (estimate, not read from the dashboard) |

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
