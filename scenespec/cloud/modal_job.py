"""One shell script on one Modal H200 in the stock Halo image, with the checkout copied in and the volume mounted.
The base model comes from the volume's cache (the Hub is switched off); adapters are folders on the volume. With
JOB_ONLINE=1 the Hub is on and the job gets the Modal secret with the Hugging Face token, for an adapter named by repo.
The staged checkout holds no test, fresh or held-out file, except files named in JOB_EXTRA (repo paths, comma
separated), which is how the set A task file gets in. JOB_GPU names another GPU type (default H200). Costs money: estimate first, log in project_logs/MODAL_LOG.md.

    JOB_TIMEOUT_S=1500 modal run --detach scenespec/cloud/modal_job.py --name m_x --script "python -m scenespec.eval ..."

Log and outputs land in the volume under runs/: modal volume get halo-runs runs/<name>.log <local>
"""
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT = "/mnt/halo"
ONLINE = os.environ.get("JOB_ONLINE", "") == "1"
FORBIDDEN = ("test_v0", "fresh_v0", "heldout_v1", "heldout_v2", "heldout_rare", "rl_pool")

app = modal.App("gpu-job")
image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env({"HF_HOME": f"{MOUNT}/hf", "HF_HUB_OFFLINE": "0" if ONLINE else "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
if modal.is_local():
    from scenespec.cloud.hf_job_eval import REPO, stage

    staged = stage(tempfile.mkdtemp(prefix="modal_job_"))
    extra = [p for p in os.environ.get("JOB_EXTRA", "").split(",") if p]
    for path in extra:
        shutil.copy(REPO / path, staged / path)
    allowed = {Path(p).name for p in extra}
    bad = [str(p) for p in staged.rglob("*") if p.name not in allowed and any(k in p.name for k in FORBIDDEN)]
    assert not bad, bad
    image = image.add_local_dir(staged / "scenespec", "/checkout/scenespec")
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, gpu=os.environ.get("JOB_GPU", "H200"), volumes={MOUNT: volume}, timeout=int(os.environ.get("JOB_TIMEOUT_S", "1500")), retries=0,
              secrets=[modal.Secret.from_name("huggingface-secret")])          # always attached: the container must see the same objects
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
    call = run.spawn(script, name)
    print(f"spawned {call.object_id}")
