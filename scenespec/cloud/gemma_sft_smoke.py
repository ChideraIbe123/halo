"""SFT smoke test: Gemma 4 26B-A4B with attention LoRA on one Modal H200, a few steps, to measure memory and
time per step. Not a training run: nothing is saved.

DRAFT, NOT RUN. It costs GPU money: ask the participant first and log it in project_logs/MODAL_LOG.md.
The Halo that runs is the 1.3.0 inside the image, launched through whitehalo as human-docs/modal.md shows.

    modal run scenespec/cloud/gemma_sft_smoke.py --data scenespec/data/sft_smoke_v0.jsonl --out scenespec/results/gemma_sft_smoke_v0.json
"""
import json
import subprocess
import threading
import time
from pathlib import Path

import modal

RUN_NAME = "gemma-sft-smoke-v0"
MODEL = "google/gemma-4-26B-A4B-it"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT = "/mnt/halo"

app = modal.App(RUN_NAME)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{MOUNT}/hf",
          "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets", "TMPDIR": f"{MOUNT}/tmp", "HALO_DATA_ROOT": MOUNT, "HALO_IN_CONTAINER": "1"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", volumes={MOUNT: volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=30 * 60, retries=0)
def smoke(rows: list[str], max_steps: int, batch_size: int, max_length: int) -> dict:
    import os      # noqa: PLC0415
    import whitehalo as wh      # noqa: PLC0415 - exists only inside the image

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "data"):
        (Path(MOUNT) / sub).mkdir(parents=True, exist_ok=True)
    data = Path(MOUNT) / "data" / f"{RUN_NAME}.jsonl"
    data.write_text("\n".join(rows) + "\n")
    peak = {"mib": 0}
    stop = threading.Event()

    def watch():
        while not stop.wait(2.0):
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
            peak["mib"] = max(peak["mib"], *(int(v) for v in used)) if used else peak["mib"]

    threading.Thread(target=watch, daemon=True).start()
    os.chdir("/workspace")
    entries = dict(
        moe_balancing="none", expert_parallel_size=1, attn_implementation="sdpa", assistant_message_template="<|turn>model\n", pad_token="<pad>",
        use_peft=True, lora_r=64, lora_alpha=128, lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], learning_rate=1.0e-4,
        per_device_train_batch_size=batch_size, gradient_accumulation_steps=1, max_steps=max_steps, max_length=max_length, packing=False,
        save_strategy="no", logging_steps=1, logging_first_step=True, report_to="none", remove_unused_columns=False, dataloader_num_workers=2, seed=0,
    )
    config = wh.InlineConfig(model_name_or_path=MODEL, output_dir=Path(MOUNT) / "checkpoints" / RUN_NAME, dataset=(str(data),),
                             extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in entries.items()))
    start = time.time()
    result = wh.sft(config)
    seconds = time.time() - start
    stop.set()
    volume.commit()
    return dict(run=RUN_NAME, model=MODEL, returncode=result.returncode, seconds=round(seconds, 1), gpu_peak_used_mib=peak["mib"], rows=len(rows), config=entries)


@app.local_entrypoint()
def main(data: str, out: str, max_steps: int = 50, batch_size: int = 4, max_length: int = 1024):
    rows = [line for line in Path(data).read_text().splitlines() if line.strip()]
    # a deadline on our side as well: a container that cannot start is otherwise restarted for as long as we wait
    result = smoke.spawn(rows, max_steps, batch_size, max_length).get(timeout=2100)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
