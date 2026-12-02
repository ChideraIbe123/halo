"""Text-only inference with base Gemma 4 on one Modal H200: one greedy answer and k sampled answers per task.

Each run costs GPU money: ask the participant first and log it in project_logs/MODAL_LOG.md.

    modal run scenespec/cloud/gemma_infer.py::download          # CPU: fetch the weights into the volume once
    modal run scenespec/cloud/gemma_infer.py --tasks scenespec/data/pilot_v0.jsonl --out scenespec/results/gemma_base_pilot_v0_outputs.json
    modal run --detach scenespec/cloud/gemma_infer.py --no-wait --tasks <tasks> --out <local path>     # long job: survives a dropped connection;
                                                                                                      # the result lands in the volume under results/

Needs the Modal secret `huggingface-secret` (HF_TOKEN) and an accepted Gemma licence on that account.
"""
import json
import sys
import time
from pathlib import Path

import modal

RUN_NAME = "gemma-infer-v0"
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
ANSWER_MARK = "\x00ANSWER\x00"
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


@app.function(image=image, gpu="H200", volumes={MOUNT: volume}, secrets=secrets, timeout=30 * 60, retries=0)
def generate(prompts: list[dict], samples: int, max_new_tokens: int, temperature: float, seed: int, batch_size: int, adapter: str = "", prompt_style: str = "thinking_off", result_name: str = "") -> dict:
    """prompts: [{"id", "prompt"}]. `adapter` is a LoRA folder in the volume, or "" for the base model.
    `prompt_style`: "thinking_off" renders the chat template with enable_thinking=False, which opens the model turn
    with an empty thought channel; "training" ends the prompt at the bare model turn, the text Halo's SFT trains on.
    Returns the outputs and the run's measurements."""
    import torch      # noqa: PLC0415 - exists only inside the image
    from huggingface_hub import snapshot_download      # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

    start = time.time()
    path = snapshot_download(MODEL, revision=REVISION)
    downloaded = time.time()
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"          # batched generation continues from the right end of every row
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel      # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    loaded = time.time()
    after_load = torch.cuda.max_memory_allocated()
    torch.manual_seed(seed)
    outputs, new_tokens = {}, 0
    chat = lambda item: item.get("messages") or [{"role": "user", "content": item["prompt"]}]      # noqa: E731
    for first in range(0, len(prompts), batch_size):
        batch = prompts[first: first + batch_size]
        if prompt_style == "training":
            # the conversation rendered with an answer, cut where the answer starts: byte for byte the training prefix
            texts = [tokenizer.apply_chat_template([*chat(item), {"role": "assistant", "content": ANSWER_MARK}], tokenize=False).split(ANSWER_MARK)[0] for item in batch]
            encoded = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
        else:
            encoded = tokenizer.apply_chat_template([chat(item) for item in batch], add_generation_prompt=True, enable_thinking=False, padding=True,
                                                    return_tensors="pt", return_dict=True).to(model.device)
        width = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            greedy = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False)
            # sampled answers double the cost of a scoring run: they are generated only when asked for (samples > 0)
            sampled = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=0.95, num_return_sequences=samples) if samples else greedy[:0]
        decode = lambda row: tokenizer.decode(row[width:], skip_special_tokens=True).strip()      # noqa: E731
        new_tokens += int((greedy[:, width:] != tokenizer.pad_token_id).sum()) + int((sampled[:, width:] != tokenizer.pad_token_id).sum())
        for k, item in enumerate(batch):
            outputs[item["id"]] = dict(greedy=decode(greedy[k]), sampled=[decode(row) for row in sampled[k * samples: (k + 1) * samples]],
                                       prompt_tokens=int(encoded["attention_mask"][k].sum()))
    done = time.time()
    # the exact text the model is prompted with, and the same conversation with an answer, to compare with training
    example = chat(prompts[0])
    rendered = dict(inference_prompt=tokenizer.apply_chat_template(example, add_generation_prompt=True, enable_thinking=False, tokenize=False),
                    with_answer=tokenizer.apply_chat_template([*example, {"role": "assistant", "content": "ANSWER"}], tokenize=False), first_prompt_text=tokenizer.decode(encoded["input_ids"][0][-40:]))
    result = dict(run=RUN_NAME, model=MODEL, revision=REVISION, adapter=adapter, prompt_style=prompt_style, gpu=torch.cuda.get_device_name(0), dtype="bfloat16", samples=samples, temperature=temperature,
                top_p=0.95, max_new_tokens=max_new_tokens, seed=seed, batch_size=batch_size, download_s=round(downloaded - start, 1), load_s=round(loaded - downloaded, 1),
                generate_s=round(done - loaded, 1), total_s=round(done - start, 1), new_tokens=new_tokens,
                gpu_bytes_after_load=int(after_load), gpu_peak_bytes_allocated=int(torch.cuda.max_memory_allocated()), gpu_peak_bytes_reserved=int(torch.cuda.max_memory_reserved()),
                gpu_total_bytes=int(torch.cuda.get_device_properties(0).total_memory), rendered=rendered, outputs=outputs)
    if result_name:
        # the result also goes to the volume, so a launch that was detached or lost its connection can be collected later
        (Path(MOUNT) / "results").mkdir(parents=True, exist_ok=True)
        (Path(MOUNT) / "results" / f"{result_name}.json").write_text(json.dumps(result, indent=1) + "\n")
        volume.commit()
    return result


@app.local_entrypoint()
def main(tasks: str, out: str, samples: int = 0, max_new_tokens: int = 256, temperature: float = 0.8, seed: int = 0, batch_size: int = 8, adapter: str = "", prompt_style: str = "thinking_off", limit: int = 0, fewshot: str = "", offset: int = 0, wait: bool = True, hint: bool = False, hints: str = "", hint_version: int = -1, timeout_s: int = 0):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scenespec.prompt import build_fewshot_messages, build_hint_prompt, build_prompt, clean_hint      # noqa: PLC0415 - the checkout is on the path only on the local side

    with open(tasks) as f:
        rows = [json.loads(line) for line in f]
    saved_hints = {k: clean_hint(v["greedy"]) for k, v in json.loads(Path(hints).read_text())["outputs"].items()} if hints else {}      # second pass of the two-pass mode
    prompts = [dict(id=row["id"], prompt=build_hint_prompt(row["text"], row["contract"], None if hint_version < 0 else hint_version) if hint else build_prompt(row["text"], row["contract"], saved_hints.get(row["id"])))
               for row in rows][offset: (offset + limit) if limit else None]
    if fewshot:          # a JSONL of verified training examples to show before every task
        examples = [json.loads(line) for line in Path(fewshot).read_text().splitlines() if line.strip()]
        prompts = [dict(id=row["id"], messages=build_fewshot_messages(row["text"], row["contract"], examples)) for row in rows][offset: (offset + limit) if limit else None]
    name = Path(out).stem
    # a run with a money cap gets a hard time limit: the container is stopped when it is reached
    call = (generate.with_options(timeout=timeout_s) if timeout_s else generate).spawn(prompts, samples, max_new_tokens, temperature, seed, batch_size, adapter, prompt_style, name)
    if not wait:
        # launched with `modal run --detach`: the run goes on without this process; collect the result from the volume
        print(f"spawned {call.object_id}; collect with: modal volume get halo-runs results/{name}.json {out}")
        return
    # a deadline on our side as well: a container that cannot start is otherwise restarted for as long as we wait
    result = call.get(timeout=35 * 60)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "outputs"}, indent=1))
