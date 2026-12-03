"""Report-only, CPU only, saved answers only: a three-way vote on the object size. No model is run and no reference
size is used to build any version; references are used only to score. The rules were fixed by the participant and
logged in DECISIONS.md (2026-12-03, morning) before anything here was scored.

Voters: base Gemma with the few-shot prompt, a teacher-taught adapter (v3u), and the adapter trained on Gemma's own
answers (v6b). Voted size: each voter's object size sorted, then the median per extent. One voter unreadable: the
geometric mean of the other two. Only one readable: that one. None: no vote, the plain answer is returned.
Putting it in: the largest voted extent goes on the axis where the host answer had its largest, and so on.
Reference-free check: stage 1, every stage 2 check except the two size-plausibility checks, and stage 3.

  A  the main adapter's answer with the voted size.
  B  A if it passes the reference-free check; else v6b's answer with the voted size; else the few-shot answer with
     the voted size; first that passes. None passes: the main adapter's plain answer.
  C  B, but only when the object name is not a training name of the main adapter; else its plain answer.
  D  B with another adapter (v5) as the main one.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.size_vote --out scenespec/results/size_vote_v0.json
"""
import argparse
import collections
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.pooled_unseen import failed, split
from scenespec.analysis.variants import DATA, RESULTS, report, score
from scenespec.geometry import Contract
from scenespec.vote import passes_reference_free, put_in, read_size, vote

def reference_free(job):
    """[passes] for each text of one task: stage 1, stage 2 without the two size-plausibility checks, stage 3."""
    from scenespec import simcheck      # noqa: PLC0415 - imported in the worker

    warnings.filterwarnings("ignore")
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(job["menagerie"]))      # noqa: E731
    return job["id"], [passes_reference_free(text, job["contract"], sim) for text in job["texts"]]


def chain_picks(tasks, answer, main, voters, hosts, trained, menagerie):
    """Version C for one choice of models: ({task id: answer text}, Counter of chain steps). `voters` vote on the
    size; `hosts` are tried in order with the voted size and the first that passes the reference-free check is
    returned, else the main model's plain answer. A task whose object name is in `trained` gets the plain answer;
    pass an empty set to vote on every task (version B)."""
    voted = {t["id"]: vote([read_size(answer[m][t["id"]]) for m in voters]) for t in tasks}
    todo = [t for t in tasks if t["object_name"] not in trained and voted[t["id"]]]
    proposal = {t["id"]: [put_in(answer[m][t["id"]], voted[t["id"]]) for m in hosts] for t in todo}
    with ProcessPoolExecutor(10) as pool:
        ok = dict(pool.map(reference_free, [dict(id=t["id"], texts=proposal[t["id"]], contract=Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"]), menagerie=menagerie) for t in todo], chunksize=4))
    picks, steps = {}, collections.Counter()
    for t in tasks:
        key = t["id"]
        if t["object_name"] in trained:
            picks[key], step = answer[main][key], "0: training name, plain answer"
        elif key not in ok or not any(ok[key]):
            picks[key], step = answer[main][key], "4: plain answer of the main model"
        else:
            k = ok[key].index(True)
            picks[key], step = proposal[key][k], f"{k + 1}: voted size in the answer of host {k + 1}"
        steps[step] += 1
    return picks, steps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    load = lambda name: {k: v["greedy"] for k, v in json.loads((RESULTS / name).read_text())["outputs"].items()}      # noqa: E731
    files = dict(fewshot=["gemma_base_fewshot_dev_v0_outputs.json", "gemma_base_fewshot_v0_dev2_v0_outputs.json"], v3u=["hf/d_dev.json"], v6b=["hf/m_dev.json"], v5=["hf/i_dev.json"])
    answer = {label: {k: v for name in names for k, v in load(name).items()} for label, names in files.items()}
    trained = {json.loads(line)["object_name"] for line in (DATA / "sft_v3u_verified.jsonl").read_text().splitlines() if line.strip()}
    voted = {t["id"]: vote([read_size(answer[m][t["id"]]) for m in ("fewshot", "v3u", "v6b")]) for t in tasks}
    hosts = ("v3u", "v6b", "fewshot", "v5")
    proposal = {t["id"]: {m: put_in(answer[m][t["id"]], voted[t["id"]]) if voted[t["id"]] else None for m in hosts} for t in tasks}
    contract = lambda t: Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"])      # noqa: E731
    with ProcessPoolExecutor(10) as pool:
        ok = {key: dict(zip(hosts, flags)) for key, flags in pool.map(reference_free, [dict(id=t["id"], texts=[proposal[t["id"]][m] for m in hosts], contract=contract(t), menagerie=args.menagerie) for t in tasks], chunksize=4)}

    def chain(key, main):
        for step, host in enumerate((main, "v6b", "fewshot"), 1):
            if ok[key][host]:
                return proposal[key][host], f"{step}: {('main adapter' if step == 1 else host)} answer with the voted size"
        return answer[main][key], "4: plain answer of the main adapter"

    picks, steps = {v: {} for v in ("v3u", "A", "B", "C", "D", "v5", "v6b", "fewshot")}, {v: collections.Counter() for v in "BCD"}
    for t in tasks:
        key = t["id"]
        for label in ("v3u", "v5", "v6b", "fewshot"):
            picks[label][key] = answer[label][key]
        picks["A"][key] = proposal[key]["v3u"] or answer["v3u"][key]
        picks["B"][key], step = chain(key, "v3u")
        steps["B"][step] += 1
        if t["object_name"] in trained:
            picks["C"][key], step = answer["v3u"][key], "0: training name, plain answer"
        else:
            picks["C"][key], step = chain(key, "v3u")
        steps["C"][step] += 1
        picks["D"][key], step = chain(key, "v5")
        steps["D"][step] += 1
    scored = {("greedy" if v == "v3u" else v): score(tasks, {k: dict(greedy=text, sampled=[]) for k, text in chosen.items()}, sizes, args.menagerie) for v, chosen in picks.items()}
    differs = {v: [k for k in picks["v3u"] if picks[v][k] != picks["v3u"][k]] for v in picks if v != "v3u"}
    versions = report(scored, differs, tasks)
    versions["v3u"], scored["v3u"] = versions.pop("greedy"), scored.pop("greedy")
    by_id = {t["id"]: t for t in tasks}
    unseen = [t["id"] for t in tasks if scored["v3u"][t["id"]]["group"] == "unseen_object"]
    for v, rows in scored.items():
        pooled = [rows[k] for k in unseen]
        versions[v]["pooled_257"] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows))
        versions[v]["pooled_unseen"]["counts"] = dict(tasks=len(pooled), passed=sum(r["passed"] is True for r in pooled), size_in_range=sum(split(r)[0] for r in pooled), other_checks_pass=sum(split(r)[1] for r in pooled))
        versions[v]["failed_checks_257"] = dict(collections.Counter(c for r in rows.values() if r["passed"] is not True for c in failed(r)).most_common())
    base = "v5"          # D is also compared with its own main adapter
    d_help = [k for k in scored["D"] if scored["D"][k]["passed"] and not scored[base][k]["passed"]]
    d_hurt = [k for k in scored["D"] if not scored["D"][k]["passed"] and scored[base][k]["passed"]]
    versions["D"]["against_v5"] = dict(help=len(d_help), hurt=len(d_hurt), help_names=dict(collections.Counter(by_id[k]["object_name"] for k in d_help).most_common()),
                                       hurt_names=dict(collections.Counter(by_id[k]["object_name"] for k in d_hurt).most_common()))
    v3u = versions["v3u"]
    rule = {}
    for v in "ABCD":
        e = versions[v]
        a, b, c = e["dev"]["unseen_object"]["passed"] > v3u["dev"]["unseen_object"]["passed"], e["dev2"]["all"]["passed"] >= v3u["dev2"]["all"]["passed"], e["pooled_257"]["passed"] - v3u["pooled_257"]["passed"]
        rule[v] = dict(beats_v3u_on_dev_unseen_object=a, not_below_v3u_on_dev2=b, ahead_on_pooled_257_by=c, meets_rule=bool(a and b and c >= 8))
    notes = dict(voters_readable=dict(collections.Counter(sum(read_size(answer[m][t["id"]]) is not None for m in ("fewshot", "v3u", "v6b")) for t in tasks)),
                 training_name_tasks=sum(t["object_name"] in trained for t in tasks), chain_steps={v: dict(sorted(c.items())) for v, c in steps.items()})
    out = dict(note="Report only. Saved greedy answers; real checker, stages 1 to 3, size tolerance 0; no reference size is used to build any version.", files=files, notes=notes, adoption_rule=rule, versions=versions)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    Path(args.out).with_name(Path(args.out).stem + "_picks.json").write_text(json.dumps(picks) + "\n")
    for v, e in versions.items():
        print(v, "| dev", " ".join(f"{g}={x['passed']}/{x['of']}" for g, x in e["dev"].items()), "| dev2", e["dev2"]["all"]["passed"], "| 257:", e["pooled_257"]["passed"], "| unseen", e["pooled_unseen"]["counts"],
              "| s4", e["stage4"]["dev"]["percent"], e["stage4"]["dev2"]["percent"], "|", {k: x for k, x in e.get("against_greedy", {}).items() if k != "same_verdict"}, e.get("against_v5", ""), e["failed_checks_257"])
    print(json.dumps(notes, indent=1), json.dumps(rule, indent=1))


if __name__ == "__main__":
    main()
