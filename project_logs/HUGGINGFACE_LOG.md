# Hugging Face log

One entry per Hugging Face Jobs run or other paid Hugging Face use, failed and cancelled ones included. Private
backups to Hub repos are logged in MODAL_LOG.md, where the upload jobs ran.

## Running total

| Jobs | GPU hours | Dollars spent |
|---|---|---|
| 1 | 0.014 H200 (52 s) | about 0.07 (estimate: 52 s running at 5.00 dollars an hour; credit read by the participant on 2026-12-02 before it: 139.62; one unrelated a100-large job that day is not ours) |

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
