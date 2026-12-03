# Hugging Face log

One entry per Hugging Face Jobs run or other paid Hugging Face use, failed and cancelled ones included. Private
backups to Hub repos are logged in MODAL_LOG.md, where the upload jobs ran.

## Running total

| Jobs | GPU hours | Dollars spent |
|---|---|---|
| 0 | 0 | 0 (credit read by the participant on 2026-12-02: 139.62 dollars; one unrelated a100-large job that day is not ours) |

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

### 2026-12-02. Smoke test: prepared, NOT launched

- What: one h200 job on the Halo image that downloads base Gemma to the job's disk, loads it, writes one answer to
  a private bucket. Timeout 12 minutes, so at most 1.00 dollar. Launcher: `scenespec/cloud/hf_job_smoke.py`
  (prints the two commands; it never runs `hf`).
- Why not launched: this machine is not logged in to Hugging Face (`hf auth whoami`: "Not logged in"), and the
  token lives only in the Modal secret. Launching needs `hf auth login` with a token that has `job.write`.
