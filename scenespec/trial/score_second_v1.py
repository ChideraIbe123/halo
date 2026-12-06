"""TRIAL ONLY: score the second model's saved answers on one task set with the eval command's own checker (stages 1
to 3), self-splice and donor vote. One code fence around an answer is removed before the JSON stage for EVERY row,
base and tuned alike (scenespec.eval.strip_code_fence). The donor vote has three donors, since this model has no
thinking mode: base few-shot v0, the adapter at strength 0.5, base direct size question.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.trial.score_second_v1 --tasks <tasks.jsonl> --sizes <sizes.json> --answers <answers.json> --out <result.json>
"""
import argparse
import json
import os
import warnings
from pathlib import Path

from scenespec import simcheck
from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.variants import DATA, score
from scenespec.eval import donor_voted_answers, self_spliced_answers, strip_code_fence
from scenespec.size_lookup import fill


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tasks", "sizes", "answers", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))      # noqa: E731
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    sizes = json.loads(Path(args.sizes).read_text())
    fill(sizes, tasks)
    names = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    saved = json.loads(Path(args.answers).read_text())
    answers, f = saved["outputs"], strip_code_fence
    versions, steps = {"base, plain prompt": {k: f(v["base"]) for k, v in answers.items()}, "base, few-shot v0": {k: f(v["fewshot"]) for k, v in answers.items()}}, {}
    fences = dict(base=sum(f(v["base"]) != v["base"] for v in answers.values()), fewshot=sum(f(v["fewshot"]) != v["fewshot"] for v in answers.values()))
    for adapter in saved["adapters"]:
        entries = {k: dict(greedy=f(v["adapters"][adapter]["greedy"]), fewshot=f(v["fewshot"]), **({"donor": f(v["adapters"][adapter]["donor"]), "size_direct": v["size_direct"], "size_think": None} if "donor" in v["adapters"][adapter] else {}))
                   for k, v in answers.items()}
        fences[adapter] = sum(f(v["adapters"][adapter]["greedy"]) != v["adapters"][adapter]["greedy"] for v in answers.values())
        spliced, steps[f"{adapter}, self-splice"] = self_spliced_answers(tasks, entries, names, sim)
        voted, steps[f"{adapter}, donor vote"] = donor_voted_answers(tasks, entries, names, sim, think=False)
        versions.update({f"{adapter}, alone": {k: v["greedy"] for k, v in entries.items()}, f"{adapter}, self-splice": {k: v["greedy"] for k, v in spliced.items()},
                         f"{adapter}, donor vote (three donors)": {k: v["greedy"] for k, v in voted.items()}})
    table = {}
    for label, chosen in versions.items():
        rows = score(tasks, {k: dict(greedy=v, sampled=[]) for k, v in chosen.items()}, sizes, args.menagerie)
        unseen = [r for r in rows.values() if r["group"] == "unseen_object"]
        table[label] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows), unseen_object_passed=sum(r["passed"] is True for r in unseen), unseen_object_tasks=len(unseen),
                            unseen_size_in_range=sum(split(r)[0] for r in unseen))
    out = dict(note="Trial only. Saved greedy answers; real checker, stages 1 to 3; one code fence removed from every answer.", model=saved["model"], tasks=args.tasks, seconds=saved["seconds"],
               answers_with_a_fence_removed=fences, steps=steps, table=table)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(fences=fences, table=table), indent=1))


if __name__ == "__main__":
    main()
