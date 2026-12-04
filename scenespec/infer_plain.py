"""One greedy answer per task from base Gemma or Gemma with a LoRA adapter, on this machine's GPU. Plain Python: it
runs anywhere the Halo image runs (the Modal version is scenespec/cloud/gemma_infer.py).

    python -m scenespec.infer_plain --tasks <tasks.jsonl> --out <outputs.json> [--adapter <folder or Hub id>] [--fewshot <examples.jsonl>] [--scales 1.0,0.75,0.5]

With --scales the adapter's LoRA update is multiplied by each value in turn and one output file is written per
value (<out stem>_scale<value>.json). Scale 1.0 is the trained adapter.
"""
import argparse
import json
import re
import time
from pathlib import Path

from scenespec.prompt import build_fewshot_messages, build_hint_prompt, build_prompt

MODEL, REVISION = "google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def answer_after_thinking(raw):
    """The answer of a thinking-on generation: the text after the last thought channel, without special tokens; if a
    JSON object starts in it, the text from that object on."""
    text = re.sub(r"<[^<>\n]{1,24}>", "", raw.split("<channel|>")[-1]).strip()
    start = text.find('{"version"')
    return text[start:].strip() if start >= 0 else text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--fewshot", default="")
    ap.add_argument("--scales", default="", help="comma-separated LoRA strengths; needs --adapter")
    ap.add_argument("--saved_scale", type=float, default=0.0, help="write a copy of the adapter with its LoRA update scaled by this value (lora_alpha multiplied) and load that copy")
    ap.add_argument("--saved_adapter_dir", default="", help="where the scaled copy is written")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hint", action="store_true", help="ask the size-hint question instead of asking for a scene spec")
    ap.add_argument("--samples", type=int, default=0, help="sampled answers per task besides the greedy one (top_p 0.95)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="", help="k/n: only every n-th task, starting at task k")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--view", default="", help="add the line 'view: <name>' to the prompt, for an adapter trained with views")
    ap.add_argument("--prompts", action="store_true", help="the task file holds rows {id, prompt}: each prompt is sent as it is, as one user turn")
    ap.add_argument("--last_line", default="", help="one more line at the end of the prompt, for example 'Advantage: positive'")
    ap.add_argument("--thinking", action="store_true", help="render the chat template with thinking on; the answer is the text after the thought channel and the raw text is saved too")
    args = ap.parse_args()
    import torch      # noqa: PLC0415
    from huggingface_hub import snapshot_download      # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

    start = time.time()
    rows = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    rows = rows[: args.limit] if args.limit else rows
    if args.shard:
        part, parts = map(int, args.shard.split("/"))
        rows = rows[part::parts]
    examples = [json.loads(line) for line in Path(args.fewshot).read_text().splitlines() if line.strip()] if args.fewshot else None
    if args.prompts:
        chats = [[{"role": "user", "content": r["prompt"]}] for r in rows]
    elif args.hint:
        chats = [[{"role": "user", "content": build_hint_prompt(r["text"], r["contract"])}] for r in rows]
    else:
        chats = [build_fewshot_messages(r["text"], r["contract"], examples) if examples else [{"role": "user", "content": build_prompt(r["text"], r["contract"], view=args.view or None, last_line=args.last_line or None)}] for r in rows]
    has_tools = args.prompts and any(r.get("tools") for r in rows)
    path = snapshot_download(MODEL, revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    layers = []
    if args.adapter:
        from peft import PeftModel      # noqa: PLC0415

        adapter = args.adapter
        if args.saved_scale:
            # a scaled adapter as a saved artifact: the LoRA update is (lora_alpha / r) * B(A(x)), so multiplying
            # lora_alpha scales the whole update and leaves the weights untouched
            import shutil      # noqa: PLC0415

            source = adapter if Path(adapter).exists() else snapshot_download(adapter)
            target = Path(args.saved_adapter_dir)
            shutil.copytree(source, target, dirs_exist_ok=True)
            config = json.loads((target / "adapter_config.json").read_text())
            config["lora_alpha"] = config["lora_alpha"] * args.saved_scale
            (target / "adapter_config.json").write_text(json.dumps(config, indent=1))
            adapter = str(target)
        model = PeftModel.from_pretrained(model, adapter)
        layers = [(m, dict(m.scaling)) for m in model.modules() if isinstance(getattr(m, "scaling", None), dict) and m.scaling]
    model.eval()
    torch.manual_seed(args.seed)
    loaded = time.time()

    def sample(encoded):
        """`--samples` sampled rows per prompt, in prompt order; on running out of memory the batch is halved."""
        try:
            with torch.inference_mode():
                return list(model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature, top_p=0.95, num_return_sequences=args.samples))
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            half = encoded["input_ids"].shape[0] // 2
            if half == 0:
                raise
            return sample({k: v[:half] for k, v in encoded.items()}) + sample({k: v[half:] for k, v in encoded.items()})

    def run():
        outputs = {}
        for first in range(0, len(rows), args.batch_size):
            if has_tools:          # tool declarations differ per row: each chat is rendered on its own, then the batch is tokenized
                texts = [tokenizer.apply_chat_template(chat, tools=row.get("tools") or None, add_generation_prompt=True, enable_thinking=args.thinking, tokenize=False)
                         for chat, row in zip(chats[first: first + args.batch_size], rows[first: first + args.batch_size])]
                encoded = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(model.device)
            else:
                encoded = tokenizer.apply_chat_template(chats[first: first + args.batch_size], add_generation_prompt=True, enable_thinking=args.thinking, padding=True, return_tensors="pt",
                                                        return_dict=True).to(model.device)
            width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
                greedy = model.generate(**encoded, max_new_tokens=args.max_new_tokens, do_sample=False)
            sampled = sample(dict(encoded)) if args.samples else []
            decode = lambda ids: tokenizer.decode(ids[width:], skip_special_tokens=True).strip()      # noqa: E731
            for k, (row, ids) in enumerate(zip(rows[first: first + args.batch_size], greedy)):
                outputs[row["id"]] = dict(greedy=decode(ids), sampled=[decode(r) for r in sampled[k * args.samples: (k + 1) * args.samples]])
                if args.prompts:          # lets a report count answers cut at the token limit
                    outputs[row["id"]]["new_tokens"] = int((ids[width:] != tokenizer.pad_token_id).sum())
                if row.get("tools"):          # a tool call is written in special tokens: keep the raw text
                    outputs[row["id"]]["raw"] = tokenizer.decode(ids[width:], skip_special_tokens=False).replace(tokenizer.pad_token, "")
                if args.thinking:
                    raw = tokenizer.decode(ids[width:], skip_special_tokens=False)
                    outputs[row["id"]].update(greedy=answer_after_thinking(raw), raw=raw, new_tokens=int((ids[width:] != tokenizer.pad_token_id).sum()))
            if args.thinking:          # long batches: keep what is done
                Path(args.out).with_suffix(".partial.json").write_text(json.dumps(dict(outputs=outputs)))
                print(json.dumps(dict(done=len(outputs), of=len(rows), seconds=round(time.time() - loaded, 1))), flush=True)
            if args.samples and (first // args.batch_size) % 20 == 19:          # a long run keeps what it has if it is cut off
                Path(args.out).with_suffix(".partial.json").write_text(json.dumps(dict(outputs=outputs)))
                print(json.dumps(dict(done=len(outputs), of=len(rows), seconds=round(time.time() - loaded, 1))), flush=True)
        return outputs

    scales = [float(v) for v in args.scales.split(",")] if args.scales else [None]
    for scale in scales:
        if scale is not None:
            for module, original in layers:          # the LoRA update is added as scaling * B(A(x)): multiply the scaling
                for name, value in original.items():
                    module.scaling[name] = value * scale
        began = time.time()
        outputs = run()
        out = Path(args.out) if scale is None else Path(args.out).with_name(f"{Path(args.out).stem}_scale{scale:g}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(model=MODEL, revision=REVISION, adapter=args.adapter, adapter_scale=scale, saved_scale=args.saved_scale, lora_layers_scaled=len(layers), fewshot=args.fewshot, batch_size=args.batch_size, view=args.view, last_line=args.last_line, thinking=args.thinking,
                                       decoding="greedy", samples=args.samples, temperature=args.temperature if args.samples else None, top_p=0.95 if args.samples else None, seed=args.seed, shard=args.shard,
                                       max_new_tokens=args.max_new_tokens, tasks=len(rows), load_s=round(loaded - start, 1), generate_s=round(time.time() - began, 1),
                                       gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), outputs=outputs), indent=1) + "\n")
        print(json.dumps(dict(wrote=str(out), scale=scale, generate_s=round(time.time() - began, 1), lora_layers_scaled=len(layers))), flush=True)


if __name__ == "__main__":
    main()
