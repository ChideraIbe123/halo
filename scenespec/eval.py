"""The single eval command: score base Gemma, or base Gemma with a LoRA adapter, on a task file.

    python -m scenespec.eval --data scenespec/data/dev_v0.jsonl --seed 0 --bootstrap_mujoco                      # base model
    python -m scenespec.eval --data scenespec/data/dev_v0.jsonl --seed 0 --bootstrap_mujoco --adapter <folder>   # tuned

It runs on one GPU in the stock Halo image and installs nothing. Each task gets ONE greedy answer, with the chat
template's thinking switched off, for the base model and the adapter alike. Greedy decoding does not depend on
the seed, so runs with different seeds give the same score; the seed is set and reported all the same.

The metric is the share of supported tasks whose answer passes checker stages 1 to 3 (strict JSON, geometry and
real-size ranges, MuJoCo compile and settle). With --bootstrap_mujoco, pinned MuJoCo wheels are fetched into a
temporary folder; if that fails the score covers stages 1 and 2 only and the output says so.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import tempfile
import warnings
from pathlib import Path

from scenespec.bootstrap import bootstrap_menagerie, bootstrap_mujoco
from scenespec.prompt import build_hint_prompt, build_prompt, clean_hint
from scenespec.run_pilot import score_tasks, summarize

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
SIZES = Path(__file__).parent / "data" / "sizes_v3_reviewed.json"
# The frozen test set is scored only when the participant says so, with --frozen_test_ok.
FROZEN_TEST_SHA256_PREFIX = "03c19164af0d"
HINT_NEW_TOKENS = 40


def generate(tasks, model_name, revision, adapter, seed, batch_size, max_new_tokens, two_pass=False):
    """{task id: {"greedy": text}}: one greedy answer per task from the model on this machine's GPU. With `two_pass`,
    the base model (adapter switched off) first says how big each task's object is, and the answer is then written
    from the prompt with that hint; each entry also carries its "hint". No reference size is used in either pass."""
    import torch      # noqa: PLC0415 - the scoring path must import without torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

    torch.manual_seed(seed)
    path = model_name
    if not Path(model_name).exists():
        from huggingface_hub import snapshot_download      # noqa: PLC0415

        path = snapshot_download(model_name, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"          # batched generation continues from the right end of every row
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel      # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    def answer(prompts, new_tokens):
        """One greedy answer per prompt, in order."""
        texts = []
        for first in range(0, len(prompts), batch_size):
            chats = [[{"role": "user", "content": prompt}] for prompt in prompts[first: first + batch_size]]
            encoded = tokenizer.apply_chat_template(chats, add_generation_prompt=True, enable_thinking=False, padding=True, return_tensors="pt", return_dict=True).to(model.device)
            width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
                rows = model.generate(**encoded, max_new_tokens=new_tokens, do_sample=False)
            texts += [tokenizer.decode(row[width:], skip_special_tokens=True).strip() for row in rows]
        return texts

    hints = [None] * len(tasks)
    if two_pass:
        questions = [build_hint_prompt(task["text"], task["contract"]) for task in tasks]
        if adapter:
            with model.disable_adapter():          # the hint comes from the base model
                hints = [clean_hint(text) for text in answer(questions, HINT_NEW_TOKENS)]
        else:
            hints = [clean_hint(text) for text in answer(questions, HINT_NEW_TOKENS)]
    specs = answer([build_prompt(task["text"], task["contract"], hint) for task, hint in zip(tasks, hints)], max_new_tokens)
    return {task["id"]: dict(greedy=spec, **({"hint": hint} if two_pass else {})) for task, spec, hint in zip(tasks, specs, hints)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="task file (JSONL)")
    ap.add_argument("--model", default=MODEL, help="base model: a local folder or a HuggingFace id")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--adapter", default="", help="LoRA adapter: a local folder or a HuggingFace id; empty scores the base model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", default=str(SIZES))
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--bootstrap_mujoco", action="store_true", help="fetch pinned MuJoCo wheels into a temp folder for stage 3; on failure score stages 1 and 2")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"), help="use an installed MuJoCo with these Menagerie models instead of the bootstrap")
    ap.add_argument("--answers", help="score these saved answers ({'outputs': {id: {'greedy': text}}}) instead of running a model")
    ap.add_argument("--out", help="also write every task's result here")
    ap.add_argument("--two_pass", action="store_true", help="first ask the base model how big the object is, then answer with that hint in the prompt (for a model trained that way)")
    ap.add_argument("--frozen_test_ok", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")          # MuJoCo warns once per compiled scene about the gripper attachment
    data = Path(args.data).read_bytes()
    if hashlib.sha256(data).hexdigest().startswith(FROZEN_TEST_SHA256_PREFIX) and not args.frozen_test_ok:
        sys.exit("this is the frozen test set; it is scored only with --frozen_test_ok")
    tasks = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    sizes = json.loads(Path(args.sizes).read_text())
    sim, stages, note = None, "1-2", "stage 3 not requested"
    if args.bootstrap_mujoco and not args.menagerie:
        try:
            folder = tempfile.mkdtemp(prefix="scenespec_")
            report = bootstrap_mujoco(folder)
            args.menagerie = bootstrap_menagerie(folder)["root"]
            note = f"bootstrapped mujoco {report['mujoco']} in {report['seconds']} s"
        except Exception as error:      # any failure here means "no simulator": say so and score stages 1 and 2
            note = f"bootstrap failed, stages 1 and 2 only: {type(error).__name__}: {error}"
    elif args.menagerie:
        note = "installed mujoco"
    if args.menagerie:
        simcheck = importlib.import_module("scenespec.simcheck")      # needs mujoco
        sim, stages = (lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))), "1-3"
    if args.answers:
        answers = json.loads(Path(args.answers).read_text())["outputs"]
    else:
        answers = generate(tasks, args.model, args.revision, args.adapter, args.seed, args.batch_size, args.max_new_tokens, args.two_pass)
    results = score_tasks(tasks, "greedy", sizes, generated=answers, sim=sim)
    summary = summarize(results, "greedy", note, False)
    if args.out:
        Path(args.out).write_text(json.dumps(dict(summary=summary, results=results, outputs=answers), indent=1) + "\n")
    rates = summary["rates"]
    print(json.dumps(dict(metric="pass_rate_percent", value=rates["all"]["percent"], stages=stages, stage3=note, seed=args.seed, decoding="greedy, one try", passes=2 if args.two_pass else 1,
                          model="saved answers: " + args.answers if args.answers else args.model, adapter=args.adapter or None, data=args.data, tasks=len(tasks), scored=summary["scored"],
                          unsupported=sum(summary["unsupported"].values()), by_group={g: r for g, r in rates.items()})))


if __name__ == "__main__":
    main()
