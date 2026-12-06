"""Report-only, CPU only: the bigger leaderboard. Every model with saved answers on dev (257), set A (210), the
1,000 generated items (seed 20261206) and a fixed 150-item subsample of them; stages 1 to 3. Rows that already
have a score on file (leaderboard_dev_v0.json, set_a_v0.json, the eval command's own runs) are copied, not rescored.
Set B, the test set and the fresh set are never read. Cost per scene is the run's dollars by token count over
its answered tasks.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.leaderboard_v2 --out scenespec/results/leaderboard_v2.json [--notes <table.md>]
"""
import argparse
import json
import os
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.variants import DATA, RESULTS, score

SETS = {          # label: (task file, sizes file)
    "dev": (DATA / "dev_v0_plus_dev2_v0.jsonl", DATA / "sizes_v3_names_reviewed.json"),
    "set_a": (DATA / "heldout_v2_set_a.jsonl", DATA / "sizes_heldout_v2.json"),
    "gen1000": (RESULTS / "modal" / "m_gen_items.jsonl", RESULTS / "modal" / "m_gen_sizes.json"),
    "gen150": (RESULTS / "modal" / "m_gen_items_sub150.jsonl", RESULTS / "modal" / "m_gen_sizes.json"),
}
# label: (file tag, service, model and settings)
MODELS = {
    "gpt-6.2-astra xhigh": ("astra", "openai", "gpt-6.2-astra, reasoning effort xhigh"),
    "gpt-6.2-sol": ("sol", "openai", "gpt-6.2-sol, reasoning effort left at the model's default"),
    "grok-4.7": ("grok", "xai", "grok-4.7, default reasoning"),
    "grok-4.3": ("grok43", "xai", "grok-4.3, default reasoning"),
    "DeepSeek-V4-Pro (Nebius)": ("deepseek", "nebius", "deepseek-ai/DeepSeek-V4-Pro-0813, reasoning_effort low"),
    "Kimi-K3.1-Pro (Nebius)": ("kimi", "nebius", "moonshotai/Kimi-K3.1-Pro, reasoning_effort low"),
    "GLM-5.4 (Nebius)": ("glm", "nebius", "zai-org/GLM-5.4, reasoning_effort low"),
    "Nemotron-3-Ultra (Nebius)": ("nemotron", "nebius", "nvidia/Nemotron-3-Ultra-550b-a55b, reasoning_effort low"),
    "muse-spark-open (Nebius)": ("muse", "nebius", "meta-models/muse-spark-open, reasoning_effort low"),
}
PROMPTS = {"plain prompt": "plain", "few-shot v1": "fewshot_v1"}
OLD_DEV = {"gpt-6.2-astra xhigh, plain prompt", "gpt-6.2-astra xhigh, few-shot v1", "grok-4.7, plain prompt", "grok-4.7, few-shot v1", "Gemma 4 26B, plain prompt"}
GEMMA = {"Gemma 4 26B, plain prompt": ("m_gen_base.json", None), "Ours: v11 seed 0 adapter alone": ("m_gen_ours.json", None), "Ours: v11 seed 0 with the self-splice": ("m_gen_ours.json", "self_splice"),
         "Ours: v11 seed 0 with the donor vote (official entry)": ("m_gen_ours.json", "donor_vote")}
GEMMA_DEV = {"Ours: v11 seed 0 adapter alone": None, "Ours: v11 seed 0 with the self-splice": "self_splice", "Ours: v11 seed 0 with the donor vote (official entry)": "donor_vote"}
GEMMA_SET_A = {"Gemma 4 26B, plain prompt": "Gemma 4 26B, plain prompt", "Ours: v11 seed 0 adapter alone": "v11 seed 0 alone", "Ours: v11 seed 0 with the self-splice": "v11 seed 0, self-splice",
               "Ours: v11 seed 0 with the donor vote (official entry)": "v11 seed 0, donor vote"}


def counts(rows, ids=None):
    rows = [r for r in rows if ids is None or r["id"] in ids]
    part = lambda group: [r for r in rows if r["group"] == group]      # noqa: E731
    return dict(passed=sum(r["passed"] is True for r in rows), of=len(rows), seen_passed=sum(r["passed"] is True for r in part("seen_object")), seen_of=len(part("seen_object")),
                unseen_passed=sum(r["passed"] is True for r in part("unseen_object")), unseen_of=len(part("unseen_object")), size_in_range=sum(split(r)[0] for r in rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    tasks = {name: [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()] for name, files in SETS.items()}
    sizes = {name: json.loads(files[1].read_text()) for name, files in SETS.items()}
    sub = {t["id"] for t in tasks["gen150"]}
    old_dev, old_a = json.loads((RESULTS / "leaderboard_dev_v0.json").read_text()), json.loads((RESULTS / "set_a_v0.json").read_text())["table"]
    out = {}
    for label, (file, key) in GEMMA.items():          # our own rows: the eval command's own results, copied
        saved = json.loads((RESULTS / "modal" / file).read_text())
        rows = (saved[key] if key else saved)["results"]
        row = out[label] = dict(service="modal", source="the eval command's own run on Modal", sets=dict(gen1000=counts(rows), gen150=counts(rows, sub)))
        if label in GEMMA_DEV:
            dev = json.loads((RESULTS / "modal" / "m_dev_dv.json").read_text())
            row["sets"]["dev"] = counts((dev[GEMMA_DEV[label]] if GEMMA_DEV[label] else dev)["results"])
        else:
            row["sets"]["dev"] = dict(passed=old_dev[label]["passed"], of=old_dev[label]["of"])
        row["sets"]["set_a"] = dict(passed=old_a[GEMMA_SET_A[label]]["passed"], of=old_a[GEMMA_SET_A[label]]["of"], size_in_range=old_a[GEMMA_SET_A[label]]["size_in_range"])
    for model, (tag, service, settings) in MODELS.items():
        for prompt, kind in PROMPTS.items():
            label, row = f"{model}, {prompt}", dict(service=service, model=settings, sets={})
            if label in OLD_DEV:
                row["sets"]["dev"] = dict(passed=old_dev[label]["passed"], of=old_dev[label]["of"], dollars_per_scene=old_dev[label]["dollars_per_scene"], source="leaderboard_dev_v0.json")
                old = old_a[label + " (flattered by the references)"]
                run = json.loads((RESULTS / f"frontier_{tag}_{'fewshot_v1' if kind != 'plain' else 'plain'}_set_a_outputs.json").read_text())
                row["sets"]["set_a"] = dict(passed=old["passed"], of=old["of"], size_in_range=old["size_in_range"], dollars_per_scene=round(run["dollars"] / run["answered"], 4), source="set_a_v0.json")
            for name in SETS:
                path = RESULTS / f"frontier_{tag}_{kind}_{name}_outputs.json"
                if name in row["sets"] or not path.exists():
                    continue
                run = json.loads(path.read_text())
                answered = [t for t in tasks[name] if run["outputs"].get(t["id"], {}).get("greedy")]
                rows = score(tasks[name], {t["id"]: run["outputs"].get(t["id"]) or dict(greedy="", sampled=[]) for t in tasks[name]}, sizes[name], args.menagerie)
                row["sets"][name] = dict(counts(rows.values()), answered=len(answered), dollars=run["dollars"], dollars_per_scene=round(run["dollars"] / max(run["answered"], 1), 4), input_tokens=run["input_tokens"],
                                         cached_input_tokens=run["cached_input_tokens"], output_tokens=run["output_tokens"], reasoning_tokens=run["reasoning_tokens"], complete=len(answered) == len(tasks[name]))
                if name == "gen1000":
                    row["sets"]["gen150"] = dict(counts(rows.values(), sub), source="the 150 subsample tasks of the gen1000 answers")
                print(label, name, row["sets"][name], flush=True)
            if row["sets"]:
                out[label] = row
    result = dict(note="Stages 1 to 3, one answer per task. gen1000: the 1,000 generated items, seed 20261206 (500 seen, 500 unseen); gen150: a fixed subsample of them (items whose index mod 20 is 0, 7 or 13: 75 seen, 75 unseen). "
                       "Size ranges of set A and of the generated unseen names come from the OpenAI and xAI models, so models of those two labs are flattered there.", rows=out)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    cell = lambda r, name: "" if name not in r["sets"] else f"{r['sets'][name]['passed']}" + ("" if r["sets"][name].get("complete", True) else f" (of {r['sets'][name]['answered']} answered)")      # noqa: E731
    cost = lambda r: next((f"{r['sets'][n]['dollars_per_scene']:.4f}" for n in ("gen1000", "dev", "gen150", "set_a") if r["sets"].get(n, {}).get("dollars_per_scene") is not None), "")      # noqa: E731
    gen = lambda r, name: "" if name not in r["sets"] else f"{r['sets'][name]['seen_passed']} / {r['sets'][name]['unseen_passed']}"      # noqa: E731
    lines = ["| Row | dev /257 | set A /210 | generated /1,000 | seen / unseen of 500 | subsample /150 | seen / unseen of 75 | dollars per scene |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {label} | {cell(r, 'dev')} | {cell(r, 'set_a')} | {cell(r, 'gen1000')} | {gen(r, 'gen1000')} | {cell(r, 'gen150')} | {gen(r, 'gen150')} | {cost(r)} |" for label, r in out.items()]
    if args.notes:
        Path(args.notes).write_text("\n".join(lines) + "\n\n" + result["note"] + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
