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
import math
import os
import statistics
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.pooled_unseen import failed, split
from scenespec.analysis.variants import DATA, RESULTS, report, score
from scenespec.geometry import Contract
from scenespec.spec import SpecError, dump_spec, parse_spec

SIZE_CHECKS = ("object_size_plausible", "target_size_plausible")


def read_size(text):
    """The sorted object size an answer wrote, or None. Lenient: the answer need not pass stage 1 as a whole."""
    try:
        size = json.loads(text)["object"]["size_m"]
        ok = len(size) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 and math.isfinite(v) for v in size)
    except (ValueError, TypeError, KeyError, IndexError):
        return None
    return sorted(float(v) for v in size) if ok else None


def vote(sizes):
    """Per sorted extent: the median of three, the geometric mean of two, the single one, or None."""
    readable = [s for s in sizes if s]
    if len(readable) == 3:
        return [statistics.median(s[k] for s in readable) for k in range(3)]
    if len(readable) == 2:
        return [round(math.sqrt(readable[0][k] * readable[1][k]), 4) for k in range(3)]
    return readable[0] if readable else None


def put_in(text, voted):
    """The answer with the voted size, rank for rank on its own axes, as JSON text; None when the answer is unreadable."""
    try:
        spec = json.loads(dump_spec(parse_spec(text)))
    except SpecError:
        return None
    order = sorted(range(3), key=lambda k: (spec["object"]["size_m"][k], k))
    for rank, k in enumerate(order):
        spec["object"]["size_m"][k] = voted[rank]
    return json.dumps(spec)


def reference_free(job):
    """[passes] for each text of one task: stage 1, stage 2 without the two size-plausibility checks, stage 3."""
    from scenespec import geometry, simcheck      # noqa: PLC0415 - imported in the worker

    warnings.filterwarnings("ignore")
    out = []
    for text in job["texts"]:
        try:
            spec = parse_spec(text or "")
        except SpecError:
            out.append(False)
            continue
        checks = geometry.check_geometry(spec, job["contract"], {"objects": {}, "targets": {}})      # empty references: no size reference is read
        ok = all(value is True for name, value in checks.items() if name not in SIZE_CHECKS)
        if ok:
            sim, _ = simcheck.check_sim(spec, job["contract"].relation, Path(job["menagerie"]))
            ok = all(sim.values())
        out.append(ok)
    return job["id"], out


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
