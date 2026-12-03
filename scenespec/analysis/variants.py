"""Report-only tests of inference variants on saved answers, CPU only. No reference size is used to build any
variant; references are used only to score. Every rule below was fixed before scoring.

Splice: put the object size the few-shot prompt wrote into tuned v3's scene for the same task. v3 keeps everything
else, and its orientation: its largest side gets the few-shot answer's largest value, the middle the middle, the
smallest the smallest. If the spliced scene fails a reference-free check (bounds, fit, overlap, stage 3), v3's
original answer is kept. No other repair. A few-shot answer with no readable object size: v3's answer.
  splice_a: on every task.   splice_b: only when the object name is not a training name.

Consensus: among v3's six candidates that pass the reference-free filter, the one whose sorted object size is
closest to the others: the smallest mean, over the other passing candidates, of the worst-case |log ratio| across
the three extents. Ties go to the earlier candidate (greedy first). One passes: that one. None: greedy. No hint.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.variants --out scenespec/results/variants_v3.json
"""
import argparse
import collections
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.select_sim import distance, filter_task
from scenespec.geometry import Contract
from scenespec.run_pilot import wilson
from scenespec.spec import SpecError, dump_spec, parse_spec

DATA, RESULTS = Path(__file__).parents[1] / "data", Path(__file__).parents[1] / "results"


def spliced(v3_text, fewshot_text):
    """v3's spec with the few-shot answer's object size, rank for rank, as JSON text; None when either is unreadable."""
    try:
        mine, theirs = json.loads(dump_spec(parse_spec(v3_text))), sorted(parse_spec(fewshot_text).object.size_m)
    except SpecError:
        return None
    order = sorted(range(3), key=lambda k: (mine["object"]["size_m"][k], k))      # index of v3's smallest, middle, largest side
    for rank, k in enumerate(order):
        mine["object"]["size_m"][k] = theirs[rank]
    return json.dumps(mine)


def score_chunk(job):
    from scenespec import controller, run_pilot, simcheck      # noqa: PLC0415 - imported in the worker

    warnings.filterwarnings("ignore")
    menagerie = Path(job["menagerie"])
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, menagerie)      # noqa: E731
    arm = lambda spec, relation: controller.check_controller(spec, relation, menagerie)      # noqa: E731
    return run_pilot.score_tasks(job["tasks"], job["method"], job["sizes"], generated=job["generated"], sim=sim, controller=arm)


def score(tasks, generated, sizes, menagerie, method="greedy"):
    jobs = [dict(tasks=tasks[k: k + 12], method=method, sizes=sizes, generated={t["id"]: generated[t["id"]] for t in tasks[k: k + 12]}, menagerie=menagerie) for k in range(0, len(tasks), 12)]
    with ProcessPoolExecutor(10) as pool:
        return {row["id"]: row for chunk in pool.map(score_chunk, jobs) for row in chunk}


def report(scored, choice_differs, tasks):
    """The tables for each version: dev by bucket, second dev, pooled unseen with the two checks, stage 4, and for
    versions other than the reference the helps and hurts against it by name."""
    by_id = {t["id"]: t for t in tasks}
    rate = lambda rows, key="passed": dict(passed=sum(r[key] is True for r in rows), of=len(rows), percent=round(100 * sum(r[key] is True for r in rows) / len(rows), 1) if rows else None,      # noqa: E731
                                           interval95=wilson(sum(r[key] is True for r in rows), len(rows)))
    out, base = {}, scored["greedy"]
    for version, rows in scored.items():
        part = lambda test: [r for r in rows.values() if test(by_id[r["id"]], r)]      # noqa: E731,B023
        pooled = part(lambda t, r: r["group"] == "unseen_object")
        splits = [split(r) for r in pooled]
        judged = lambda which: part(lambda t, r: t["which"] == which and r["stage4_supported"])      # noqa: E731
        entry = dict(dev={g: rate(part(lambda t, r, g=g: t["which"] == "dev" and (g == "all" or r["group"] == g))) for g in ("all", "seen_object", "unseen_object", "unseen_pair")},
                     dev2=dict(all=rate(part(lambda t, r: t["which"] == "dev2")), without_reviewer_only=rate(part(lambda t, r: t["which"] == "dev2" and t["evidence"] != "reviewer_only")),
                               real=rate(part(lambda t, r: t["which"] == "dev2" and not t["synthetic"])), synthetic=rate(part(lambda t, r: t["which"] == "dev2" and t["synthetic"]))),
                     pooled_unseen=dict(passes=rate(pooled), object_size_in_range=round(100 * sum(a for a, _ in splits) / len(pooled), 1), all_other_checks_pass=round(100 * sum(b for _, b in splits) / len(pooled), 1)),
                     stage4=dict(dev=rate(judged("dev"), "stage4_any"), dev2=rate(judged("dev2"), "stage4_any")))
        if version in choice_differs:
            changed = choice_differs[version]
            helped = [k for k in changed if rows[k]["passed"] and not base[k]["passed"]]
            hurt = [k for k in changed if not rows[k]["passed"] and base[k]["passed"]]
            entry["against_greedy"] = dict(answers_that_differ=len(changed), help=len(helped), hurt=len(hurt), same_verdict=len(changed) - len(helped) - len(hurt),
                                           help_names=dict(collections.Counter(by_id[k]["object_name"] for k in helped).most_common()),
                                           hurt_names=dict(collections.Counter(by_id[k]["object_name"] for k in hurt).most_common()))
        out[version] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    load = lambda name: json.loads((RESULTS / name).read_text())["outputs"]      # noqa: E731
    six = load("gemma_sft_v3_dev_v0_plus_dev2_samples5_outputs.json")
    fewshot = {**load("gemma_base_fewshot_dev_v0_outputs.json"), **load("gemma_base_fewshot_v0_dev2_v0_outputs.json")}
    trained = {json.loads(line)["object_name"] for line in (DATA / "sft_v3_verified.jsonl").read_text().splitlines() if line.strip()}
    contract = lambda t: Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"])      # noqa: E731
    greedy = {t["id"]: six[t["id"]]["greedy"] for t in tasks}
    # splice
    proposals = {t["id"]: spliced(greedy[t["id"]], fewshot[t["id"]]["greedy"]) for t in tasks}
    with ProcessPoolExecutor(10) as pool:
        ok = dict(pool.map(filter_task, [dict(id=t["id"], texts=[proposals[t["id"]] or ""], contract=contract(t), menagerie=args.menagerie) for t in tasks], chunksize=4))
        candidates = dict(pool.map(filter_task, [dict(id=t["id"], texts=[six[t["id"]]["greedy"], *six[t["id"]]["sampled"]], contract=contract(t), menagerie=args.menagerie) for t in tasks], chunksize=4))
    picks, notes = {v: {} for v in ("greedy", "splice_a", "splice_b", "filter_only", "consensus")}, dict(fewshot_size_unreadable=0, splice_fails_a_reference_free_check=0, tasks_with_a_training_name=0)
    for t in tasks:
        key, texts = t["id"], [six[t["id"]]["greedy"], *six[t["id"]]["sampled"]]
        usable = proposals[key] is not None and ok[key][0][0]
        notes["fewshot_size_unreadable"] += proposals[key] is None
        notes["splice_fails_a_reference_free_check"] += proposals[key] is not None and not ok[key][0][0]
        notes["tasks_with_a_training_name"] += t["object_name"] in trained
        picks["greedy"][key] = greedy[key]
        picks["splice_a"][key] = proposals[key] if usable else greedy[key]
        picks["splice_b"][key] = proposals[key] if usable and t["object_name"] not in trained else greedy[key]
        passing = [k for k, (good, _) in enumerate(candidates[key]) if good]
        picks["filter_only"][key] = texts[passing[0]] if passing else greedy[key]
        if len(passing) >= 2:
            spread = lambda k: sum(distance(candidates[key][k][1], candidates[key][j][1]) for j in passing if j != k) / (len(passing) - 1)      # noqa: E731,B023
            picks["consensus"][key] = texts[min(passing, key=lambda k: (spread(k), k))]
        else:
            picks["consensus"][key] = picks["filter_only"][key]
    scored = {v: score(tasks, {k: dict(greedy=text, sampled=[]) for k, text in chosen.items()}, sizes, args.menagerie) for v, chosen in picks.items()}
    scored["best_of_six"] = score(tasks, {t["id"]: dict(greedy=six[t["id"]]["greedy"], sampled=[six[t["id"]]["greedy"], *six[t["id"]]["sampled"]]) for t in tasks}, sizes, args.menagerie, "best_of_k")
    differs = {v: [k for k in greedy if picks[v][k] != greedy[k]] for v in picks if v != "greedy"}
    out = dict(notes=notes, versions=report(scored, differs, tasks))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    Path(args.out).with_name(Path(args.out).stem + "_picks.json").write_text(json.dumps(picks) + "\n")
    for v, e in out["versions"].items():
        print(v, "| dev", " ".join(f"{g}={x['percent']}" for g, x in e["dev"].items()), "| dev2", " ".join(f"{g}={x['percent']}" for g, x in e["dev2"].items()), "| pooled", e["pooled_unseen"]["passes"]["percent"],
              e["pooled_unseen"]["object_size_in_range"], e["pooled_unseen"]["all_other_checks_pass"], "| s4", e["stage4"]["dev"]["percent"], e["stage4"]["dev2"]["percent"], "|", e.get("against_greedy", ""))
    print(json.dumps(notes))


if __name__ == "__main__":
    main()
