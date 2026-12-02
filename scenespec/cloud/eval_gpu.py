"""Run the single eval command (scenespec/eval.py) as the judges would: stock Halo image, one H200, the checkout
copied in, nothing installed, no HuggingFace token, the Hub switched off. The base model comes from the volume's cache.

Each run costs GPU money: ask the participant first and log it in project_logs/MODAL_LOG.md.

    modal run --detach scenespec/cloud/eval_gpu.py --data scenespec/data/dev_v0.jsonl --seed 0 --name eval_dev_v0_base_seed0
    modal run --detach scenespec/cloud/eval_gpu.py --data scenespec/data/dev_v0.jsonl --seed 0 --name eval_dev_v0_sft_v2_seed0 --adapter /mnt/halo/checkpoints/gemma-sft-v2/checkpoint-2534

The result lands in the volume: modal volume get halo-runs results/<name>.json <local path>
"""
import json
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "scenespec-eval-gpu"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT = "/mnt/halo"
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/checkout")

app = modal.App(APP_NAME)
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env({"HF_HOME": f"{MOUNT}/hf", "HF_HUB_OFFLINE": "1"})
         .add_local_dir(REPO / "scenespec", "/checkout/scenespec", ignore=["results", "__pycache__", "data/test_v0.jsonl", "data/sizes_v1.json"]))
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, gpu="H200", volumes={MOUNT: volume}, timeout=25 * 60, retries=0)
def run_eval(data: str, seed: int, adapter: str, name: str, two_pass: bool = False, sizes: str = "") -> dict:
    command = ["python", "-m", "scenespec.eval", "--data", data, "--seed", str(seed), "--bootstrap_mujoco", "--out", f"/tmp/{name}_rows.json"]
    if adapter:
        command += ["--adapter", adapter]
    if two_pass:
        command += ["--two_pass"]
    if sizes:
        command += ["--sizes", sizes]
    start = time.time()
    done = subprocess.run(command, cwd="/checkout", capture_output=True, text=True)
    lines = done.stdout.strip().splitlines()
    result = dict(command=" ".join(command), returncode=done.returncode, seconds=round(time.time() - start, 1), printed=json.loads(lines[-1]) if done.returncode == 0 and lines else None,
                  stderr_tail=done.stderr[-3000:], rows=json.loads(Path(f"/tmp/{name}_rows.json").read_text()) if done.returncode == 0 else None)
    (Path(MOUNT) / "results").mkdir(parents=True, exist_ok=True)
    (Path(MOUNT) / "results" / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    volume.commit()
    return {k: v for k, v in result.items() if k != "rows"}


@app.local_entrypoint()
def main(data: str, name: str, seed: int = 0, adapter: str = "", two_pass: bool = False, sizes: str = ""):
    if "test_v0" in data:
        raise SystemExit("the frozen test set is not scored from here")
    call = run_eval.spawn(data, seed, adapter, name, two_pass, sizes)
    print(f"spawned {call.object_id}; collect with: modal volume get halo-runs results/{name}.json scenespec/results/{name}.json")
