"""The single eval command: score base Gemma, or base Gemma with a LoRA adapter, on a task file.

    python -m scenespec.eval --data scenespec/data/dev_v0.jsonl --seed 0 --bootstrap_mujoco                      # base model
    python -m scenespec.eval --data scenespec/data/dev_v0.jsonl --seed 0 --bootstrap_mujoco --adapter <folder>   # tuned

--adapter takes a Hub ID or a local folder; without it the base model is scored. --seed sets the seed. Each system
prints one JSON line, and the LAST line printed is the judged score. A size range comes from --sizes first, then
from the other reviewed file and the size table (scenespec/size_lookup.py); a task whose object or target has no
range anywhere is named in a printed line and counted as unsupported. Fresh items: scenespec/make_items.py.

It runs on one GPU in the stock Halo image and installs nothing. Each task gets ONE greedy answer, with the chat
template's thinking switched off, for the base model and the adapter alike. Greedy decoding does not depend on
the seed, so runs with different seeds give the same score; the seed is set and reported all the same.

The metric is the share of supported tasks whose answer passes checker stages 1 to 3 (strict JSON, geometry and
real-size ranges, MuJoCo compile and settle). With --bootstrap_mujoco, pinned MuJoCo wheels are fetched into a
temporary folder; if that fails the command stops with an error and scores nothing, unless --allow_no_stage3 is given.
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

from scenespec.bootstrap import bootstrap_menagerie, bootstrap_mujoco
from scenespec.geometry import Contract, unsupported_reason
from scenespec.infer_plain import answer_after_thinking
from scenespec.prompt import build_fewshot_messages, build_hint_prompt, build_prompt, build_size_question, clean_hint, read_size_line
from scenespec.run_pilot import score_tasks, summarize
from scenespec.size_lookup import fill
from scenespec.spec import SpecError, parse_spec
from scenespec.tasks.parse import parse
from scenespec.vote import choose, choose_donor_vote, choose_self_splice

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DATA = Path(__file__).parent / "data"
SIZES = DATA / "sizes_v3_reviewed.json"
# The frozen test set is scored only when the participant says so, with --frozen_test_ok.
FROZEN_TEST_SHA256_PREFIX = "03c19164af0d"
HINT_NEW_TOKENS = 40
DONOR_DIRECT_TOKENS, DONOR_BATCH = 64, 32          # the donor vote's size question: token limit with thinking off, and batch size
AUX_FOLDER = "aux"          # the second adapter of the size vote sits in this subfolder of the main adapter


def generate(tasks, model_name, revision, adapter, seed, batch_size, max_new_tokens, two_pass=False, vote=None, self_splice=None, donor_vote=None, tuned_vote=None):
    """({task id: {"greedy": text}}, seconds per phase): one greedy answer per task from the model on this machine's
    GPU. With `two_pass`, the base model (adapter switched off) first says how big each task's object is, and the
    answer is then written from the prompt with that hint; each entry also carries its "hint". With `vote` (and an
    adapter), tasks whose object name is not in vote["names"] also get "fewshot", the base model's answer to the
    few-shot prompt, and "aux", the second adapter's answer. No reference size is used anywhere."""
    import torch      # noqa: PLC0415 - the scoring path must import without torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

    clock, seconds = time.time(), {}

    def lap(name):
        nonlocal clock
        seconds[name], clock = round(time.time() - clock, 1), time.time()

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

        if not Path(adapter).exists():
            from huggingface_hub import snapshot_download      # noqa: PLC0415

            adapter = snapshot_download(adapter)
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    lap("load")

    def answer(chats, new_tokens, batch=batch_size):
        """One greedy answer per chat, in order."""
        texts = []
        for first in range(0, len(chats), batch):
            encoded = tokenizer.apply_chat_template(chats[first: first + batch], add_generation_prompt=True, enable_thinking=False, padding=True, return_tensors="pt", return_dict=True).to(model.device)
            width = encoded["input_ids"].shape[1]
            with torch.inference_mode():
                rows = model.generate(**encoded, max_new_tokens=new_tokens, do_sample=False)
            texts += [tokenizer.decode(row[width:], skip_special_tokens=True).strip() for row in rows]
        return texts

    one_turn = lambda prompts: [[{"role": "user", "content": prompt}] for prompt in prompts]      # noqa: E731
    hints = [None] * len(tasks)
    if two_pass:
        questions = one_turn([build_hint_prompt(task["text"], task["contract"]) for task in tasks])
        if adapter:
            with model.disable_adapter():          # the hint comes from the base model
                hints = [clean_hint(text) for text in answer(questions, HINT_NEW_TOKENS)]
        else:
            hints = [clean_hint(text) for text in answer(questions, HINT_NEW_TOKENS)]
    specs = answer(one_turn([build_prompt(task["text"], task["contract"], hint) for task, hint in zip(tasks, hints)]), max_new_tokens)
    lap("answers")
    out = {task["id"]: dict(greedy=spec, **({"hint": hint} if two_pass else {})) for task, spec, hint in zip(tasks, specs, hints)}
    if vote and adapter:
        todo = [task for task in tasks if task["object_name"] not in vote["names"]]
        with model.disable_adapter():
            fewshot = answer([build_fewshot_messages(task["text"], task["contract"], vote["examples"]) for task in todo], max_new_tokens, vote["fewshot_batch_size"])
        lap("vote_fewshot")
        model.load_adapter(vote["adapter"] or str(Path(adapter) / AUX_FOLDER), adapter_name="aux")
        model.set_adapter("aux")
        aux = answer(one_turn([build_prompt(task["text"], task["contract"]) for task in todo]), max_new_tokens)
        lap("vote_aux")
        for task, a, b in zip(todo, fewshot, aux):
            out[task["id"]].update(fewshot=a, aux=b)
    if self_splice and adapter:
        # the same adapter at reduced strength: the LoRA update is added as scaling * B(A(x)), so the scaling is multiplied
        if vote:
            model.set_adapter("default")
        layers = [(m, dict(m.scaling)) for m in model.modules() if isinstance(getattr(m, "scaling", None), dict) and m.scaling]
        for module, original in layers:
            for name, value in original.items():
                module.scaling[name] = value * self_splice["strength"]
        todo = [task for task in tasks if task["object_name"] not in self_splice["names"]]
        donors = answer(one_turn([build_prompt(task["text"], task["contract"]) for task in todo]), max_new_tokens)
        for module, original in layers:
            module.scaling.update(original)
        lap("self_splice_donor")
        for task, donor in zip(todo, donors):
            out[task["id"]]["donor"] = donor
    if tuned_vote and adapter:
        # the adapter's own answer to the direct size question, at full strength
        todo = [task for task in tasks if task["object_name"] not in tuned_vote["names"]]
        for task, text in zip(todo, answer(one_turn([build_size_question(task["contract"]["object"]) for task in todo]), DONOR_DIRECT_TOKENS, DONOR_BATCH)):
            out[task["id"]]["size_tuned"] = text
        lap("tuned_vote_direct")
    if donor_vote and adapter:
        # donors from the base model: the few-shot prompt and the direct size question; with `think`, the size question with thinking on as well
        todo = [task for task in tasks if task["object_name"] not in donor_vote["names"]]
        questions = one_turn([build_size_question(task["contract"]["object"]) for task in todo])
        with model.disable_adapter():
            if not vote:
                for task, text in zip(todo, answer([build_fewshot_messages(task["text"], task["contract"], donor_vote["examples"]) for task in todo], max_new_tokens, donor_vote["fewshot_batch_size"])):
                    out[task["id"]]["fewshot"] = text
                lap("donor_vote_fewshot")
            direct = answer(questions, DONOR_DIRECT_TOKENS, DONOR_BATCH)
            lap("donor_vote_direct")
            thought = []
            for first in range(0, len(questions) if donor_vote["think"] else 0, DONOR_BATCH):
                encoded = tokenizer.apply_chat_template(questions[first: first + DONOR_BATCH], add_generation_prompt=True, enable_thinking=True, padding=True, return_tensors="pt", return_dict=True).to(model.device)
                width = encoded["input_ids"].shape[1]
                with torch.inference_mode():
                    rows = model.generate(**encoded, max_new_tokens=donor_vote["think_tokens"], do_sample=False)
                for row in rows:
                    raw, used = tokenizer.decode(row[width:], skip_special_tokens=False), int((row[width:] != tokenizer.pad_token_id).sum())
                    thought.append(answer_after_thinking(raw) if "<channel|>" in raw and used < donor_vote["think_tokens"] else None)          # None: the thought did not close inside the limit
            lap("donor_vote_think")
        for task, a, b in zip(todo, direct, thought or [None] * len(todo)):
            out[task["id"]].update(size_direct=a, size_think=b)
    return out, seconds


def strip_code_fence(text):
    """The answer without ONE Markdown code fence around it (a first line ``` or ```json and a last line ```); any
    other text is returned unchanged."""
    lines = (text or "").strip().split("\n")
    fenced = len(lines) >= 3 and lines[0].strip() in ("```", "```json") and lines[-1].strip() == "```" and not any("```" in line for line in lines[1:-1])
    return "\n".join(lines[1:-1]).strip() if fenced else text


def donor_voted_answers(tasks, answers, names, sim, think=False, tuned=False):
    """({task id: {"greedy": text}}, steps): the donor vote over saved or fresh answers. A task with a training name,
    or without the donors' answers, keeps its plain answer. The voters are the few-shot answer, the adapter at
    reduced strength and the direct size question; with `think`, the thinking answer votes too. With `tuned` the
    voters are the adapter's own sizes instead: full strength, reduced strength and its direct size answer."""
    def scene_size(text):
        try:
            return sorted(parse_spec(text or "").object.size_m)
        except SpecError:
            return None

    out, steps = {}, {}
    for task in tasks:
        entry, step = answers[task["id"]], "training name: plain answer"
        text = entry["greedy"]
        if task["object_name"] not in names and "donor" in entry and ("size_tuned" if tuned else "size_direct") in entry:
            contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
            if tuned:
                sizes = [scene_size(entry["greedy"]), scene_size(entry["donor"]), read_size_line(entry["size_tuned"])]
            else:
                sizes = [scene_size(entry.get("fewshot")), scene_size(entry["donor"]), read_size_line(entry["size_direct"]), read_size_line(entry.get("size_think")) if think else None]
            text, k = choose_donor_vote(entry["greedy"], entry["donor"], sizes, contract, sim)
            step = ("neither passed the reference-free check: plain answer", "voted size in the full-strength scene", "reduced-strength answer as written")[k]
        out[task["id"]] = dict(greedy=text)
        steps[step] = steps.get(step, 0) + 1
    return out, steps


def self_spliced_answers(tasks, answers, names, sim):
    """({task id: {"greedy": text}}, steps): the self-splice over saved or fresh answers. A task without a "donor"
    answer, or with a training name, keeps its plain answer."""
    out, steps = {}, {}
    for task in tasks:
        entry, step = answers[task["id"]], "training name: plain answer"
        text = entry["greedy"]
        if task["object_name"] not in names and "donor" in entry:
            contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
            text, k = choose_self_splice(entry["greedy"], entry["donor"], contract, sim)
            step = ("neither passed the reference-free check: plain answer", "reduced-strength size in the full-strength scene", "reduced-strength answer as written")[k]
        out[task["id"]] = dict(greedy=text)
        steps[step] = steps.get(step, 0) + 1
    return out, steps


def voted_answers(tasks, answers, names, sim):
    """({task id: {"greedy": text}}, steps): the size vote over saved or fresh answers. A task without "fewshot" and
    "aux" answers, or with a training name, keeps its plain answer."""
    out, steps = {}, {}
    for task in tasks:
        entry, step = answers[task["id"]], "training name: plain answer"
        text = entry["greedy"]
        if task["object_name"] not in names and "fewshot" in entry and "aux" in entry:
            contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
            text, k = choose([entry["greedy"], entry["aux"], entry["fewshot"]], [entry["fewshot"], entry["greedy"], entry["aux"]], contract, sim)
            step = ("nothing passed the reference-free check: plain answer", "voted size in the adapter's answer", "voted size in the second adapter's answer", "voted size in the few-shot answer")[k]
        out[task["id"]] = dict(greedy=text)
        steps[step] = steps.get(step, 0) + 1
    return out, steps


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
    ap.add_argument("--bootstrap_mujoco", action="store_true", help="fetch pinned MuJoCo wheels into a temp folder for stage 3; on failure stop with an error")
    ap.add_argument("--allow_no_stage3", action="store_true", help="if the MuJoCo bootstrap fails, score stages 1 and 2 and say so, instead of stopping")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"), help="use an installed MuJoCo with these Menagerie models instead of the bootstrap")
    ap.add_argument("--answers", help="score these saved answers ({'outputs': {id: {'greedy': text}}}) instead of running a model")
    ap.add_argument("--out", help="also write every task's result here")
    ap.add_argument("--two_pass", action="store_true", help="first ask the base model how big the object is, then answer with that hint in the prompt (for a model trained that way)")
    ap.add_argument("--self_splice", action="store_true", help="after the plain score, also score the self-splice (scenespec/vote.py): the adapter's own object size at reduced strength in its full-strength scene; without --adapter it does nothing and the plain score stands")
    ap.add_argument("--self_splice_strength", type=float, default=0.5)
    ap.add_argument("--donor_vote", action="store_true", help="off by default. After the plain score and the self-splice, also score the donor vote, the judged entry: for object names outside the training list the object size is the median over three fast donors: the base model's few-shot answer, the adapter at reduced strength, and the base model's answer to a direct size question; without --adapter it does nothing")
    ap.add_argument("--fast_donors", action="store_true", help="the same as --donor_vote (its earlier name)")
    ap.add_argument("--think_donor", action="store_true", help="off by default and not the judged entry: the donor vote with a fourth donor, the base model's answer to the size question with thinking on; about three times the run time")
    ap.add_argument("--donor_vote_think_tokens", type=int, default=4096)
    ap.add_argument("--tuned_vote", action="store_true", help="off by default, an experiment: the vote over the adapter's own sizes (full strength, reduced strength, its answer to the direct size question); printed before the donor vote")
    ap.add_argument("--vote", action="store_true", help="after the plain score, also score the size vote (scenespec/vote.py): an extra system result; needs --adapter")
    ap.add_argument("--vote_adapter", default="", help=f"the vote's second adapter, a local folder; default: the '{AUX_FOLDER}' subfolder of --adapter")
    ap.add_argument("--vote_fewshot", default=str(DATA / "fewshot_v0.jsonl"))
    ap.add_argument("--vote_names", default=str(DATA / "train_names_v12.json"), help="object names with a scene row in the adapter's training set; the vote leaves them alone (train_names_v3u.json for the earlier v11 and v3u adapters)")
    ap.add_argument("--vote_fewshot_batch_size", type=int, default=4)
    ap.add_argument("--strip_code_fence", action="store_true", help="off by default and not used for Gemma: remove one Markdown code fence around each answer before the JSON stage (for a model that wraps its JSON in one)")
    ap.add_argument("--frozen_test_ok", action="store_true")
    args = ap.parse_args()
    vote_name, args.donor_vote = ("donor vote with the thinking donor" if args.think_donor else "donor vote"), args.donor_vote or args.fast_donors or args.think_donor
    warnings.filterwarnings("ignore")          # MuJoCo warns once per compiled scene about the gripper attachment
    data = Path(args.data).read_bytes()
    if hashlib.sha256(data).hexdigest().startswith(FROZEN_TEST_SHA256_PREFIX) and not args.frozen_test_ok:
        sys.exit("this is the frozen test set; it is scored only with --frozen_test_ok")
    tasks = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    sizes = json.loads(Path(args.sizes).read_text())
    fill(sizes, tasks)
    no_range = {}
    for task in tasks:          # a task the parser reads whose object or target has no range anywhere: named here, counted as unsupported below
        reason = None if parse(task["text"]).reason else unsupported_reason(Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"]), sizes)
        if reason in ("no_object_size_reference", "no_target_size_reference"):
            key = (reason, task["object_name"] if "object" in reason else task["target_name"])
            no_range[key] = no_range.get(key, 0) + 1
    for (reason, name), count in sorted(no_range.items()):
        print(json.dumps(dict(unsupported=reason, name=name, tasks=count, note="no size range on file for this name; the tasks are counted as unsupported", **({"targets_with_a_range": sorted(sizes["targets"])} if "target" in reason else {}))), flush=True)
    sim, stages, note = None, "1-2", "stage 3 not requested"
    if args.bootstrap_mujoco and not args.menagerie:
        try:
            folder = tempfile.mkdtemp(prefix="scenespec_")
            report = bootstrap_mujoco(folder)
            args.menagerie = bootstrap_menagerie(folder)["root"]
            note = f"bootstrapped mujoco {report['mujoco']} in {report['seconds']} s"
        except Exception as error:      # no simulator: stop, unless the caller asked for stages 1 and 2 in that case
            if not args.allow_no_stage3:
                sys.exit(f"stage 3 cannot run: the MuJoCo bootstrap failed ({type(error).__name__}: {error}). Nothing was scored. Pass --allow_no_stage3 to score stages 1 and 2 only.")
            note = f"bootstrap failed, stages 1 and 2 only: {type(error).__name__}: {error}"
    elif args.menagerie:
        note = "installed mujoco"
    if args.menagerie:
        simcheck = importlib.import_module("scenespec.simcheck")      # needs mujoco
        sim, stages = (lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))), "1-3"
    if all(parse(task["text"]).reason or unsupported_reason(Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"]), sizes) for task in tasks):
        sys.exit("no task in this file is supported (see the lines above and the task parser's forms in scenespec/tasks/parse.py); nothing was scored")
    names = set(json.loads(Path(args.vote_names).read_text())["names"])
    seconds, began = {}, time.time()
    if args.answers:
        answers = json.loads(Path(args.answers).read_text())["outputs"]
    else:
        vote = dict(adapter=args.vote_adapter, names=names, fewshot_batch_size=args.vote_fewshot_batch_size,
                    examples=[json.loads(line) for line in Path(args.vote_fewshot).read_text().splitlines() if line.strip()]) if args.vote else None
        splice = dict(strength=args.self_splice_strength, names=names) if args.self_splice or args.donor_vote or args.tuned_vote else None
        donors = dict(names=names, think=args.think_donor, think_tokens=args.donor_vote_think_tokens, fewshot_batch_size=args.vote_fewshot_batch_size,
                      examples=[json.loads(line) for line in Path(args.vote_fewshot).read_text().splitlines() if line.strip()]) if args.donor_vote else None
        answers, seconds = generate(tasks, args.model, args.revision, args.adapter, args.seed, args.batch_size, args.max_new_tokens, args.two_pass, vote, splice, donors, dict(names=names) if args.tuned_vote else None)
    if args.strip_code_fence:
        answers = {key: {k: strip_code_fence(v) if k in ("greedy", "donor", "fewshot", "aux") else v for k, v in entry.items()} for key, entry in answers.items()}
    saved = {}

    def score_and_print(generated, system, extra):
        clock = time.time()
        results = score_tasks(tasks, "greedy", sizes, generated=generated, sim=sim)
        summary = summarize(results, "greedy", note, False)
        seconds[f"score_{system}"] = round(time.time() - clock, 1)
        saved[system] = dict(summary=summary, results=results, **extra)
        rates = summary["rates"]
        print(json.dumps(dict(metric="pass_rate_percent", value=rates["all"]["percent"], system=system, stages=stages, stage3=note, seed=args.seed, decoding="greedy, one try", passes=2 if args.two_pass else 1,
                              model="saved answers: " + args.answers if args.answers else args.model, adapter=args.adapter or None, data=args.data, tasks=len(tasks), scored=summary["scored"],
                              unsupported=sum(summary["unsupported"].values()), by_group={g: r for g, r in rates.items()}, **extra, seconds=dict(seconds, total=round(time.time() - began, 1)))), flush=True)

    if args.self_splice and not (args.adapter or args.answers):          # said first, so the plain line stays the last line printed
        print(json.dumps(dict(system="self-splice", skipped="the self-splice wraps an adapter; none was given, so the plain score stands")), flush=True)
    if args.donor_vote and not (args.adapter or args.answers):
        print(json.dumps(dict(system=vote_name, skipped="the donor vote wraps an adapter; none was given, so the plain score stands")), flush=True)
    score_and_print(answers, "plain", {})
    if args.self_splice and (args.adapter or args.answers):
        clock = time.time()
        spliced, steps = self_spliced_answers(tasks, answers, names, sim)
        seconds["self_splice_check"] = round(time.time() - clock, 1)
        score_and_print(spliced, "self-splice", dict(self_splice_steps=steps, self_splice_outputs=spliced) if args.out else dict(self_splice_steps=steps))
    if args.tuned_vote and (args.adapter or args.answers):
        voted, steps = donor_voted_answers(tasks, answers, names, sim, tuned=True)
        score_and_print(voted, "tuned vote, experiment", dict(tuned_vote_steps=steps, tuned_vote_outputs=voted) if args.out else dict(tuned_vote_steps=steps))
    if args.donor_vote and (args.adapter or args.answers):
        clock = time.time()
        voted, steps = donor_voted_answers(tasks, answers, names, sim, think=args.think_donor)
        seconds["donor_vote_check"] = round(time.time() - clock, 1)
        saved_donor = dict(donor_vote_steps=steps, donor_vote_outputs=voted)
        score_and_print(voted, vote_name, saved_donor if args.out else dict(donor_vote_steps=steps))
    if args.vote and (args.adapter or args.answers):
        clock = time.time()
        voted, steps = voted_answers(tasks, answers, names, sim)
        seconds["vote_check"] = round(time.time() - clock, 1)
        score_and_print(voted, "size vote, extra system result", dict(vote_steps=steps, vote_outputs=voted) if args.out else dict(vote_steps=steps))
    elif args.vote:
        print(json.dumps(dict(system="size vote, extra system result", skipped="the vote wraps an adapter; none was given")), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(dict(summary=saved["plain"]["summary"], results=saved["plain"]["results"], outputs=answers, vote=saved.get("size vote, extra system result"), self_splice=saved.get("self-splice"), donor_vote=saved.get(vote_name), tuned_vote=saved.get("tuned vote, experiment"), seconds=seconds), indent=1) + "\n")


if __name__ == "__main__":
    main()
