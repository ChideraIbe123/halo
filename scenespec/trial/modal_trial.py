"""TRIAL ONLY: one shell script on one Modal H100 in the stock Halo image with whitehalo installed, for the second
model trial. The Hub is on (the model is downloaded to the volume's cache on first use).

    JOB_TIMEOUT_S=900 modal run --detach scenespec/trial/modal_trial.py --name t_x --script "..."
"""
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import modal

MOUNT = "/mnt/halo"
FORBIDDEN = ("test_v0", "fresh_v0", "heldout_v1", "heldout_v2", "heldout_rare", "rl_pool")

app = modal.App("gpu-job-b")
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
         .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
         .env({"PYTHONPATH": "/workspace:/checkout", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{MOUNT}/hf",
               "HF_DATASETS_CACHE": "/tmp/hf_datasets", "HALO_DATA_ROOT": "/tmp/halo", "HALO_SCRATCH": "/tmp/halo", "HALO_IN_CONTAINER": "1"}))
if modal.is_local():
    from scenespec.cloud.hf_job_eval import stage

    from scenespec.cloud.hf_job_eval import REPO

    staged = stage(tempfile.mkdtemp(prefix="modal_trial_"))
    extra = [p for p in os.environ.get("JOB_EXTRA", "").split(",") if p]          # repo paths let in by name, as in scenespec/cloud/modal_job.py (the set A task file)
    for path in extra:
        shutil.copy(REPO / path, staged / path)
    allowed = {Path(p).name for p in extra}
    bad = [str(p) for p in staged.rglob("*") if p.name not in allowed and any(k in p.name for k in FORBIDDEN)]
    assert not bad, bad
    image = image.add_local_dir(staged / "scenespec", "/checkout/scenespec")
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, gpu=os.environ.get("JOB_GPU", "H100"), volumes={MOUNT: volume}, timeout=int(os.environ.get("JOB_TIMEOUT_S", "900")), retries=0, secrets=[modal.Secret.from_name("huggingface-secret")])
def run(script: str, name: str) -> dict:
    out = Path(MOUNT) / "runs"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(out / f"{name}.log", "w") as log:
        done = subprocess.run(["bash", "-lc", script], cwd="/checkout", stdout=log, stderr=subprocess.STDOUT)
        log.write(f"\nJOB returncode={done.returncode} seconds={time.time() - start:.1f}\n")
    volume.commit()
    return dict(returncode=done.returncode, seconds=round(time.time() - start, 1))


@app.local_entrypoint()
def main(script: str, name: str):
    print(f"spawned {run.spawn(script, name).object_id}")
