"""Text-only inference with base Gemma 4 on one Modal H200: one greedy answer and k sampled answers per task.

Each run costs GPU money: ask the participant first and log it in project_logs/MODAL_LOG.md.

    modal run scenespec/cloud/gemma_infer.py::download          # CPU: fetch the weights into the volume once
    modal run scenespec/cloud/gemma_infer.py --tasks scenespec/data/pilot_v0.jsonl --out scenespec/results/gemma_base_pilot_v0_outputs.json

Needs the Modal secret `huggingface-secret` (HF_TOKEN) and an accepted Gemma licence on that account.
"""
import json
import sys
import time
from pathlib import Path

import modal

RUN_NAME = "gemma-base-pilot-v0"
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT = "/mnt/halo"

app = modal.App(RUN_NAME)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({"HF_HOME": f"{MOUNT}/hf", "TMPDIR": f"{MOUNT}/tmp", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secrets = [modal.Secret.from_name("huggingface-secret")]


@app.function(image=image, volumes={MOUNT: volume}, secrets=secrets, timeout=60 * 60, cpu=4)
def download() -> dict:
    """Fetch the model into the volume on a CPU container, so the GPU container does not pay for the download."""
    from huggingface_hub import snapshot_download      # noqa: PLC0415 - exists only inside the image

    for sub in ("hf", "tmp"):
        (Path(MOUNT) / sub).mkdir(parents=True, exist_ok=True)
    start = time.time()
    path = snapshot_download(MODEL, revision=REVISION)
    volume.commit()
    return dict(path=path, revision=REVISION, seconds=round(time.time() - start, 1))


@app.function(image=image, gpu="H200", volumes={MOUNT: volume}, secrets=secrets, timeout=40 * 60, retries=0)
def generate(prompts: list[dict], samples: int, max_new_tokens: int, temperature: float, seed: int) -> dict:
    """prompts: [{"id", "prompt"}]. Returns the outputs and the run's measurements."""
    import torch      # noqa: PLC0415 - exists only inside the image
    from huggingface_hub import snapshot_download      # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

    start = time.time()
    path = snapshot_download(MODEL, revision=REVISION)
    downloaded = time.time()
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    loaded = time.time()
    after_load = torch.cuda.max_memory_allocated()
    torch.manual_seed(seed)
    outputs, new_tokens = {}, 0
    for item in prompts:
        encoded = tokenizer.apply_chat_template([{"role": "user", "content": item["prompt"]}], add_generation_prompt=True, enable_thinking=False,
                                                return_tensors="pt", return_dict=True).to(model.device)
        width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            greedy = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
            sampled = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95, num_return_sequences=samples)
        new_tokens += int(greedy.shape[1] - width) + int((sampled.shape[1] - width) * samples)
        decode = lambda row: tokenizer.decode(row[width:], skip_special_tokens=True).strip()      # noqa: E731
        outputs[item["id"]] = dict(greedy=decode(greedy[0]), sampled=[decode(row) for row in sampled], prompt_tokens=int(width))
    done = time.time()
    return dict(run=RUN_NAME, model=MODEL, revision=REVISION, gpu=torch.cuda.get_device_name(0), dtype="bfloat16", samples=samples, temperature=temperature,
                top_p=0.95, max_new_tokens=max_new_tokens, seed=seed, download_s=round(downloaded - start, 1), load_s=round(loaded - downloaded, 1),
                generate_s=round(done - loaded, 1), total_s=round(done - start, 1), new_tokens=new_tokens,
                gpu_bytes_after_load=int(after_load), gpu_peak_bytes_allocated=int(torch.cuda.max_memory_allocated()), gpu_peak_bytes_reserved=int(torch.cuda.max_memory_reserved()),
                gpu_total_bytes=int(torch.cuda.get_device_properties(0).total_memory), outputs=outputs)


@app.local_entrypoint()
def main(tasks: str, out: str, samples: int = 5, max_new_tokens: int = 256, temperature: float = 0.8, seed: int = 0):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scenespec.prompt import build_prompt      # noqa: PLC0415 - the checkout is on the path only on the local side

    with open(tasks) as f:
        rows = [json.loads(line) for line in f]
    prompts = [dict(id=row["id"], prompt=build_prompt(row["text"], row["contract"])) for row in rows]
    # a deadline on our side as well: a container that cannot start is otherwise restarted for as long as we wait
    result = generate.spawn(prompts, samples, max_new_tokens, temperature, seed).get(timeout=2700)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "outputs"}, indent=1))
