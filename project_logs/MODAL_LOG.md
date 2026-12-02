# Modal log

Track: modal. One entry per Modal run, failed and cancelled ones included. Workspace: `chideraibe123`.

## Running total

| Runs | GPU hours | CPU hours | Dollars spent |
|---|---|---|---|
| 1 | 0 | negligible (not measured) | negligible (not measured) |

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

### 2026-12-01, `gemma-base-pilot-v0` (drafted, not run)

- Script: `scenespec/cloud/gemma_infer.py`. Nothing has been launched. Waiting for the participant's go, for the
  Gemma licence to be accepted on HuggingFace, and for the Modal secret `huggingface-secret`.
- Estimate given to the participant, not a measurement: about 10 to 20 minutes on one H200.
