"""Halo SFT for Gemma 4 26B-A4B with attention LoRA on one Modal H200, launched through whitehalo as
human-docs/modal.md shows. The Halo that runs is the 1.3.0 inside the image.

It costs GPU money: ask the participant first and log every run in project_logs/MODAL_LOG.md.

    modal run scenespec/cloud/gemma_sft.py --data scenespec/data/sft_v1.jsonl --name gemma-sft-v1 --epochs 3 --out scenespec/results/gemma_sft_v1.json
    modal run scenespec/cloud/gemma_sft.py --data <rows> --name <run> --max-steps 50 --no-save --out <result>      # smoke test
"""
import json
import re
import subprocess
import threading
import time
from pathlib import Path

import modal

APP_NAME = "gemma-sft"
MODEL = "google/gemma-4-26B-A4B-it"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT = "/mnt/halo"

app = modal.App(APP_NAME)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({"PYTHONPATH": "/workspace", "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{MOUNT}/hf",
          "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets", "TMPDIR": f"{MOUNT}/tmp", "HALO_DATA_ROOT": MOUNT, "HALO_IN_CONTAINER": "1"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H200", volumes={MOUNT: volume}, secrets=[modal.Secret.from_name("huggingface-secret")], timeout=45 * 60, retries=0)
def train(rows: list[str], name: str, epochs: float, max_steps: int, batch_size: int, max_length: int, learning_rate: float, save: bool, seed: int, expect: dict | None = None) -> dict:
    import os      # noqa: PLC0415
    import whitehalo as wh      # noqa: PLC0415 - exists only inside the image

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "data"):
        (Path(MOUNT) / sub).mkdir(parents=True, exist_ok=True)
    data = Path(MOUNT) / "data" / f"{name}.jsonl"
    data.write_text("\n".join(rows) + "\n")
    peak = {"mib": 0}
    stop = threading.Event()

    def watch():
        while not stop.wait(2.0):
            used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
            peak["mib"] = max(peak["mib"], *(int(v) for v in used)) if used else peak["mib"]

    threading.Thread(target=watch, daemon=True).start()
    os.chdir("/workspace")
    output = Path(MOUNT) / "checkpoints" / name
    guard = dict(expected=expect, seen={}, stopped=False)

    def guard_counts():
        """Stop the run at its start if the trainable parameter count or the LoRA module counts differ from an earlier
        run's log: then the code path changed, and a comparison with that run would mix code and data."""
        patterns = dict(trainable_parameters=r"Number of trainable parameters = ([\d,]+)", lora_excluded=r"Excluded (\d+ of \d+) lora_target_modules",
                        peft_tensors=r"Aligned (\d+) trainable PEFT param tensors")
        while not stop.wait(3.0) and len(guard["seen"]) < len(patterns):
            log = output / "log" / "run.log"
            text = log.read_text(errors="ignore") if log.exists() else ""
            for key, pattern in patterns.items():
                found = re.search(pattern, text)
                if found:
                    guard["seen"][key] = found.group(1).replace(",", "")
            if any(key in guard["seen"] and str(expect[key]) != guard["seen"][key] for key in expect):
                guard["stopped"] = True
                subprocess.run(["pkill", "-f", "scripts/training/sft.py"])
                return

    if expect:
        threading.Thread(target=guard_counts, daemon=True).start()
    entries = dict(
        moe_balancing="none", expert_parallel_size=1, attn_implementation="sdpa", assistant_message_template="<|turn>model\n", pad_token="<pad>",
        use_peft=True, lora_r=64, lora_alpha=128, lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], learning_rate=learning_rate,
        lr_scheduler_type="cosine", warmup_steps=20, per_device_train_batch_size=batch_size, gradient_accumulation_steps=1, max_length=max_length, packing=False,
        logging_steps=1, logging_first_step=True, report_to="none", remove_unused_columns=False, dataloader_num_workers=2, seed=seed,
    )
    # the last epoch's adapter is kept, or nothing at all for a smoke test
    entries.update(dict(max_steps=max_steps) if max_steps > 0 else dict(num_train_epochs=epochs))
    entries.update(dict(save_strategy="epoch", save_total_limit=1, save_only_model=True) if save else dict(save_strategy="no"))
    config = wh.InlineConfig(model_name_or_path=MODEL, output_dir=output, dataset=(str(data),), extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in entries.items()))
    start = time.time()
    result = wh.sft(config)
    seconds = time.time() - start
    stop.set()
    volume.commit()
    saved = sorted(str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()) if output.exists() else []
    report = dict(run=name, model=MODEL, returncode=result.returncode, seconds=round(seconds, 1), gpu_peak_used_mib=peak["mib"], rows=len(rows), output_dir=str(output),
                saved_files=saved[:60], config=entries, guard=guard)
    (Path(MOUNT) / "results").mkdir(parents=True, exist_ok=True)
    (Path(MOUNT) / "results" / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n")       # collectable after a detached launch
    volume.commit()
    return report


@app.local_entrypoint()
def main(data: str, name: str, out: str, epochs: float = 3.0, max_steps: int = 0, batch_size: int = 4, max_length: int = 1024, learning_rate: float = 1.0e-4,
         save: bool = True, seed: int = 0, wait: bool = True, expect: str = ""):
    rows = [line for line in Path(data).read_text().splitlines() if line.strip()]
    call = train.spawn(rows, name, epochs, max_steps, batch_size, max_length, learning_rate, save, seed, json.loads(expect) if expect else None)
    if not wait:
        # launched with `modal run --detach`: the run goes on without this process; collect the result from the volume
        print(f"spawned {call.object_id}; collect with: modal volume get halo-runs results/{name}.json {out}")
        return
    # a deadline on our side as well: a container that cannot start is otherwise restarted for as long as we wait
    result = call.get(timeout=50 * 60)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
