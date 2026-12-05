"""TRIAL ONLY: one greedy answer per dev task from a second base model and its adapter, with the prompts of the eval
command: base plain, base with the few-shot v0 examples, the adapter at full strength, and the adapter at LoRA
strength 0.5 for object names outside the training list. Also checks that scaling the adapter does something.
Generation only; scoring is done elsewhere with the same eval code.

    python -m scenespec.trial.answers_second --data <tasks.jsonl> --adapter <folder> --out <answers.json> [--limit 8]
"""
import argparse
import json
import time
from pathlib import Path

from scenespec.eval import DATA
from scenespec.prompt import build_fewshot_messages, build_prompt

MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()
    import torch      # noqa: PLC0415
    from huggingface_hub import snapshot_download      # noqa: PLC0415
    from peft import PeftModel      # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

    tasks = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    tasks = tasks[: args.limit] if args.limit else tasks
    names = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    examples = [json.loads(line) for line in (DATA / "fewshot_v0.jsonl").read_text().splitlines() if line.strip()]
    clock, seconds = time.time(), {}

    def lap(name):
        nonlocal clock
        seconds[name], clock = round(time.time() - clock, 1), time.time()

    torch.manual_seed(0)
    path = snapshot_download(MODEL, revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    lap("load")

    def encode(chats):
        return tokenizer.apply_chat_template(chats, add_generation_prompt=True, padding=True, return_tensors="pt", return_dict=True).to(model.device)

    def answer(chats, batch=args.batch_size):
        texts = []
        for first in range(0, len(chats), batch):
            encoded = encode(chats[first: first + batch])
            width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
                rows = model.generate(**encoded, max_new_tokens=256, do_sample=False)
            texts += [tokenizer.decode(row[width:], skip_special_tokens=True).strip() for row in rows]
        return texts

    def last_logits():
        with torch.inference_mode():
            return model(**encode(plain[:1])).logits[0, -1].float()

    plain = [[{"role": "user", "content": build_prompt(t["text"], t["contract"])}] for t in tasks]
    base = answer(plain)
    lap("base_plain")
    fewshot = answer([build_fewshot_messages(t["text"], t["contract"], examples) for t in tasks], 4)
    lap("base_fewshot")
    base_logits = last_logits()
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    full = answer(plain)
    full_logits = last_logits()
    lap("adapter_full")
    layers = [(m, dict(m.scaling)) for m in model.modules() if isinstance(getattr(m, "scaling", None), dict) and m.scaling]
    for module, original in layers:
        for name, value in original.items():
            module.scaling[name] = value * 0.5
    todo = [k for k, t in enumerate(tasks) if t["object_name"] not in names]
    half = answer([plain[k] for k in todo])
    half_logits = last_logits()
    for module, original in layers:
        module.scaling.update(original)
    lap("adapter_half")
    distance = lambda a, b: round(float((a - b).norm()), 3)      # noqa: E731
    out = {t["id"]: dict(base=b, fewshot=f, greedy=g) for t, b, f, g in zip(tasks, base, fewshot, full)}
    for k, text in zip(todo, half):
        out[tasks[k]["id"]]["donor"] = text
    check = dict(lora_layers_scaled=len(layers), logits_base_to_full=distance(base_logits, full_logits), logits_base_to_half=distance(base_logits, half_logits), logits_half_to_full=distance(half_logits, full_logits),
                 restored=distance(last_logits(), full_logits), half_answers=len(todo), half_answers_differing_from_full=sum(out[tasks[k]["id"]]["donor"] != out[tasks[k]["id"]]["greedy"] for k in todo),
                 prompt_tokens_first_task=int(encode(plain[:1])["input_ids"].shape[1]))
    Path(args.out).write_text(json.dumps(dict(model=MODEL, revision=REVISION, adapter=args.adapter, tasks=len(tasks), seconds=seconds, scaling_check=check, gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1), outputs=out), indent=1) + "\n")
    print(json.dumps(dict(tasks=len(tasks), seconds=seconds, scaling_check=check, sample=out[tasks[0]["id"]])))


if __name__ == "__main__":
    main()
