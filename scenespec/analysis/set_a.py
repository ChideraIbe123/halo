"""Set A of held-out v2, scored once on the Mac from saved answers (rule in DECISIONS.md, 2026-12-04, night). The
Gemma answers come from scenespec/save_answers.py (the eval command's own generation path); the self-splice and the
donor vote are built by the eval command's own functions. Real checker, stages 1 to 3, references
sizes_heldout_v2.json. Set B is never read here.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.set_a --base <answers> --main <answers> [--seed1 <answers>] [--frontier label=file ...] --out <result.json>
"""
import argparse
import json
import os
import warnings
from pathlib import Path

from scenespec import simcheck
from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.variants import DATA, score
from scenespec.eval import donor_voted_answers, self_spliced_answers

RULE_MARGIN = 5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--seed1", default="")
    ap.add_argument("--frontier", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))      # noqa: E731
    tasks = [json.loads(line) for line in (DATA / "heldout_v2_set_a.jsonl").read_text().splitlines() if line.strip()]
    sizes = json.loads((DATA / "sizes_heldout_v2.json").read_text())
    names = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    outputs = lambda path: json.loads(Path(path).read_text())["outputs"]      # noqa: E731
    main_answers = outputs(args.main)
    texts = lambda answers, key="greedy": {t["id"]: (answers.get(t["id"]) or {}).get(key) or "" for t in tasks}      # noqa: E731
    final = lambda chosen: {k: v["greedy"] for k, v in chosen.items()}      # noqa: E731
    splice, splice_steps = self_spliced_answers(tasks, main_answers, names, sim)
    vote, vote_steps = donor_voted_answers(tasks, main_answers, names, sim, think=True)
    versions = {"Gemma 4 26B, plain prompt": texts(outputs(args.base)), "Gemma 4 26B, few-shot v0": texts(main_answers, "fewshot"), "v11 seed 0 alone": texts(main_answers),
                "v11 seed 0, self-splice": final(splice), "v11 seed 0, donor vote": final(vote)}
    steps = {"v11 seed 0, self-splice": splice_steps, "v11 seed 0, donor vote": vote_steps}
    if args.seed1:
        one = outputs(args.seed1)
        with_donors = {k: dict(v, **{d: main_answers[k].get(d) for d in ("fewshot", "size_direct", "size_think") if d in main_answers[k]}) for k, v in one.items()}
        s1, steps["v11 seed 1, self-splice (report only)"] = self_spliced_answers(tasks, one, names, sim)
        v1, steps["v11 seed 1, donor vote (report only)"] = donor_voted_answers(tasks, with_donors, names, sim, think=True)
        versions.update({"v11 seed 1 alone (report only)": texts(one), "v11 seed 1, self-splice (report only)": final(s1), "v11 seed 1, donor vote (report only)": final(v1)})
    for item in args.frontier:
        label, _, path = item.partition("=")
        versions[label + " (flattered by the references)"] = texts(outputs(path))
    table, rows = {}, {}
    for label, chosen in versions.items():
        rows[label] = score(tasks, {k: dict(greedy=v, sampled=[]) for k, v in chosen.items()}, sizes, args.menagerie)
        r = list(rows[label].values())
        table[label] = dict(passed=sum(x["passed"] is True for x in r), of=len(r), unsupported=sum(x["passed"] is None for x in r), no_answer=sum(not v for v in chosen.values()),
                            size_in_range=sum(split(x)[0] for x in r), other_checks_pass=sum(split(x)[1] for x in r), steps=steps.get(label))
    a, b = "v11 seed 0, self-splice", "v11 seed 0, donor vote"
    lead = table[b]["passed"] - table[a]["passed"]
    differ = [k for k in versions[a] if versions[a][k] != versions[b][k]]
    flips = {k: (rows[a][k]["passed"], rows[b][k]["passed"]) for k in versions[a] if rows[a][k]["passed"] != rows[b][k]["passed"]}
    rule = dict(self_splice=table[a]["passed"], donor_vote=table[b]["passed"], donor_vote_lead=lead, margin_needed=RULE_MARGIN, official="donor vote" if lead >= RULE_MARGIN else "self-splice",
                final_answers_differ_on=len(differ), pass_or_fail_differs_on=len(flips), only_donor_vote_passes=sum(v == (False, True) for v in flips.values()), only_self_splice_passes=sum(v == (True, False) for v in flips.values()))
    think = [main_answers[t["id"]].get("size_think") for t in tasks]
    out = dict(note="Set A, scored once. Saved greedy answers; real checker, stages 1 to 3.", tasks=len(tasks), rule=rule, table=table, thinking_finished=sum(v is not None for v in think))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    Path(args.out).with_name(Path(args.out).stem + "_rows.json").write_text(json.dumps({label: {k: dict(passed=x["passed"], size_in_range=bool(split(x)[0]), other=bool(split(x)[1]), answer=versions[label][k]) for k, x in r.items()} for label, r in rows.items()}) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
