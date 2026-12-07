"""TRIAL ONLY: greedy answers from the second base model and its adapters, in one job. Generation only.

  --prompts <rows.jsonl>:<out stem>:<max new tokens>   rows {id, prompt[, tools]}: each prompt is one user turn; a row's tool
                                                       declarations go through the chat template. Written per variant
                                                       (<out stem>_<variant>.json) with the raw text and the token count.
  --tasks <tasks.jsonl>:<out file>                     eval tasks: base plain, base few-shot v0, base direct size question,
                                                       and per adapter the answer at full strength and, for names outside
                                                       the training list, at LoRA strength 0.5.
  --adapters name=<folder>,...                         the adapters; --base adds the base model as a variant for --prompts.

    python -m scenespec.trial.generate_second --base --prompts scenespec/data/replay_prompts_v11.jsonl:/mnt/halo/runs/t_replay:512
"""
import argparse
import json
import time
from pathlib import Path

from scenespec.eval import DATA
from scenespec.prompt import build_fewshot_messages, build_prompt, build_size_question
from scenespec.trial.answers_second import MODEL, REVISION

HALF, DIRECT_TOKENS = 0.5, 64


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", action="append", default=[])
    ap.add_argument("--tasks", action="append", default=[])
    ap.add_argument("--adapters", default="")
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--no_base_tasks", action="store_true", help="for --tasks, skip the base model's answers (already saved by an earlier job); only the adapters answer")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--task_batch", type=int, default=8)
    ap.add_argument("--prompt_adapters", default="", help="only these adapters answer --prompts (comma separated); default: all")
    ap.add_argument("--kinds", default="", help="only prompt rows of these kinds (comma separated)")
    args = ap.parse_args()
    import torch      # noqa: PLC0415
    from huggingface_hub import snapshot_download      # noqa: PLC0415
    from peft import PeftModel      # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

    read = lambda path: [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]      # noqa: E731
    adapters = dict(item.split("=", 1) for item in args.adapters.split(",") if item)
    names = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    examples = read(DATA / "fewshot_v0.jsonl")
    kinds = set(args.kinds.split(",")) - {""}
    torch.manual_seed(0)
    path = snapshot_download(MODEL, revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}).eval()
    start = time.time()

    def answer(chats, new_tokens, tools=None, batch=args.batch_size):
        """[(text, raw text with special tokens, new token count)] in order; rows are batched longest first."""
        texts = [tokenizer.apply_chat_template(chat, tools=tool or None, add_generation_prompt=True, tokenize=False) for chat, tool in zip(chats, tools or [None] * len(chats))]
        order, out = sorted(range(len(texts)), key=lambda k: -len(texts[k])), [None] * len(texts)
        for first in range(0, len(order), batch):
            ids = order[first: first + batch]
            encoded = tokenizer([texts[k] for k in ids], add_special_tokens=False, padding=True, return_tensors="pt").to(model.device)
            width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
                rows = model.generate(**encoded, max_new_tokens=new_tokens, do_sample=False)
            for k, row in zip(ids, rows):
                new = row[width:]
                out[k] = (tokenizer.decode(new, skip_special_tokens=True).strip(), tokenizer.decode(new, skip_special_tokens=False).replace(tokenizer.pad_token, ""), int((new != tokenizer.pad_token_id).sum()))
        return out

    def prompts(variant, adapter):
        for item in args.prompts:
            file, stem, limit = item.rsplit(":", 2)
            rows, began = [r for r in read(file) if not kinds or r.get("kind") in kinds], time.time()
            got = answer([[{"role": "user", "content": r["prompt"]}] for r in rows], int(limit), [r.get("tools") for r in rows])
            Path(f"{stem}_{variant}.json").write_text(json.dumps(dict(model=MODEL, revision=REVISION, adapter=adapter, max_new_tokens=int(limit), batch_size=args.batch_size, tasks=len(rows), generate_s=round(time.time() - began, 1),
                                                                    outputs={r["id"]: dict(greedy=g, raw=raw, new_tokens=n) for r, (g, raw, n) in zip(rows, got)})) + "\n")
            print(json.dumps(dict(prompts=file, variant=variant, rows=len(rows), seconds=round(time.time() - began, 1), cut=sum(n >= int(limit) for _, _, n in got))), flush=True)

    sets = []
    for item in args.tasks:
        file, out = item.rsplit(":", 1)
        tasks, began = read(file), time.time()
        plain = [[{"role": "user", "content": build_prompt(t["text"], t["contract"])}] for t in tasks]
        todo = [k for k, t in enumerate(tasks) if t["object_name"] not in names]
        outputs = {t["id"]: dict(adapters={}) for t in tasks}
        if not args.no_base_tasks:
            base = answer(plain, 256, batch=8)
            fewshot = answer([build_fewshot_messages(t["text"], t["contract"], examples) for t in tasks], 256, batch=4)
            direct = answer([[{"role": "user", "content": build_size_question(tasks[k]["contract"]["object"])}] for k in todo], DIRECT_TOKENS)
            outputs = {t["id"]: dict(base=b[0], fewshot=f[0], adapters={}) for t, b, f in zip(tasks, base, fewshot)}
            for k, d in zip(todo, direct):
                outputs[tasks[k]["id"]]["size_direct"] = d[0]
        sets.append((tasks, plain, todo, outputs, out, dict(base=round(time.time() - began, 1))))
        print(json.dumps(dict(tasks=file, base_seconds=round(time.time() - began, 1), unseen=len(todo))), flush=True)
    if args.base:
        prompts("base", "")
    for name, folder in adapters.items():
        tuned = PeftModel.from_pretrained(model, folder).eval()
        layers = [(m, dict(m.scaling)) for m in tuned.modules() if isinstance(getattr(m, "scaling", None), dict) and m.scaling]
        model, keep = tuned, model
        for tasks, plain, todo, outputs, out, seconds in sets:
            began = time.time()
            full = answer(plain, 256, batch=args.task_batch)
            for module, original in layers:
                for key, value in original.items():
                    module.scaling[key] = value * HALF
            half = answer([plain[k] for k in todo], 256, batch=args.task_batch)
            for module, original in layers:
                module.scaling.update(original)
            for t, g in zip(tasks, full):
                outputs[t["id"]]["adapters"][name] = dict(greedy=g[0])
            for k, d in zip(todo, half):
                outputs[tasks[k]["id"]]["adapters"][name]["donor"] = d[0]
            seconds[name] = round(time.time() - began, 1)
            print(json.dumps(dict(adapter=name, out=out, seconds=seconds[name], lora_layers_scaled=len(layers), half_differs=sum(a[0] != full[k][0] for k, a in zip(todo, half)))), flush=True)
        for tasks, _, _, outputs, out, seconds in sets:          # written after every adapter, so a job cut short keeps what it has
            Path(out).write_text(json.dumps(dict(model=MODEL, revision=REVISION, adapters=adapters, tasks=len(tasks), seconds=seconds, task_batch=args.task_batch, outputs=outputs)) + "\n")
        if not args.prompt_adapters or name in args.prompt_adapters.split(","):
            prompts(name, folder)
        model = tuned.unload()          # the base model again, LoRA layers removed without merging
        del keep
    for tasks, _, _, outputs, out, seconds in sets:
        Path(out).write_text(json.dumps(dict(model=MODEL, revision=REVISION, adapters=adapters, tasks=len(tasks), seconds=seconds, outputs=outputs)) + "\n")
    print(json.dumps(dict(done=True, total_seconds=round(time.time() - start, 1), gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)


if __name__ == "__main__":
    main()
