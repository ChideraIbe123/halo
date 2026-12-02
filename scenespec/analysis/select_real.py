"""Score the sample, filter and pick procedure on real sampled answers. The estimate is fixed beforehand: the base
model's context hint alone. Everything here runs from saved files with a local MuJoCo; no model is called.

- greedy: the greedy answer.
- filter_only: the first candidate that passes the reference-free filter (valid JSON and bounds, fit, overlap, stage 3).
- pick_a: among candidates passing the filter, the one closest to the hint, on every task.
- pick_b: the same on tasks whose object name is not a training name; on training names, filter_only.
- best_of_all: some candidate passes the full checker (the ceiling).
No candidate passes the filter, or the hint cannot be read: the greedy answer, or the first passing candidate.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.select_real --candidates <outputs.json> --hints <hints.json> --training_rows scenespec/data/sft_v3_verified.jsonl --out <result.json>
"""
import argparse
import collections
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.hint_check import hint_extents_m
from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.select_sim import distance, filter_task
from scenespec.geometry import Contract
from scenespec.prompt import clean_hint
from scenespec.run_pilot import score_tasks, wilson

DATA = Path(__file__).parents[1] / "data"
VERSIONS = ("greedy", "filter_only", "pick_a", "pick_b", "best_of_all")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("candidates", "hints", "training_rows", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    generated, hints = json.loads(Path(args.candidates).read_text())["outputs"], json.loads(Path(args.hints).read_text())["outputs"]
    trained = {json.loads(line)["object_name"] for line in Path(args.training_rows).read_text().splitlines() if line.strip()}
    texts = {t["id"]: [generated[t["id"]]["greedy"], *generated[t["id"]]["sampled"]] for t in tasks}
    jobs = [dict(id=t["id"], texts=texts[t["id"]], contract=Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"]), menagerie=args.menagerie) for t in tasks]
    with ProcessPoolExecutor(10) as pool:
        filtered = dict(pool.map(filter_task, jobs, chunksize=4))
    choice, notes = {v: {} for v in VERSIONS[:4]}, dict(no_candidate_passes=0, hint_not_readable=0, tasks_with_a_training_name=0)
    for task in tasks:
        key, candidates = task["id"], filtered[task["id"]]
        passing = [k for k, (ok, _) in enumerate(candidates) if ok]
        hint = hint_extents_m(clean_hint(hints[key]["greedy"]))
        notes["no_candidate_passes"] += not passing
        notes["hint_not_readable"] += hint is None
        notes["tasks_with_a_training_name"] += task["object_name"] in trained
        first = passing[0] if passing else 0
        nearest = min(passing, key=lambda k: distance(candidates[k][1], hint)) if passing and hint else first
        choice["greedy"][key], choice["filter_only"][key], choice["pick_a"][key] = 0, first, nearest
        choice["pick_b"][key] = first if task["object_name"] in trained else nearest
    simcheck = __import__("scenespec.simcheck", fromlist=["check_sim"])
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))      # noqa: E731
    scored = {}
    for version in VERSIONS:
        if version == "best_of_all":
            rows = score_tasks(tasks, "best_of_k", sizes, generated={k: dict(greedy=v[0], sampled=v) for k, v in texts.items()}, sim=sim)
        else:
            rows = score_tasks(tasks, "greedy", sizes, generated={k: dict(greedy=texts[k][c], sampled=[]) for k, c in choice[version].items()}, sim=sim)
        scored[version] = {r["id"]: r for r in rows}
    by_id = {t["id"]: t for t in tasks}
    rate = lambda rows: dict(passed=sum(r["passed"] is True for r in rows), of=len(rows), percent=round(100 * sum(r["passed"] is True for r in rows) / len(rows), 1),      # noqa: E731
                             interval95=wilson(sum(r["passed"] is True for r in rows), len(rows)))
    part = lambda rows, test: [r for r in rows.values() if test(by_id[r["id"]], r)]      # noqa: E731
    out = dict(candidates_per_task=len(next(iter(texts.values()))), estimate="context hint alone, fixed before the run", notes=notes, versions={})
    for version, rows in scored.items():
        pooled = part(rows, lambda t, r: r["group"] == "unseen_object")
        splits = [split(r) for r in pooled]
        entry = dict(dev={g: rate(part(rows, lambda t, r, g=g: t["which"] == "dev" and (g == "all" or r["group"] == g))) for g in ("all", "seen_object", "unseen_object", "unseen_pair")},
                     dev2=dict(all=rate(part(rows, lambda t, r: t["which"] == "dev2")), without_reviewer_only=rate(part(rows, lambda t, r: t["which"] == "dev2" and t["evidence"] != "reviewer_only")),
                               real=rate(part(rows, lambda t, r: t["which"] == "dev2" and not t["synthetic"])), synthetic=rate(part(rows, lambda t, r: t["which"] == "dev2" and t["synthetic"]))),
                     pooled_unseen=dict(passes=rate(pooled), object_size_in_range=round(100 * sum(a for a, _ in splits) / len(pooled), 1), all_other_checks_pass=round(100 * sum(b for _, b in splits) / len(pooled), 1)))
        if version in choice and version != "greedy":
            changed = [k for k, c in choice[version].items() if c != 0]
            helped = [k for k in changed if rows[k]["passed"] and not scored["greedy"][k]["passed"]]
            hurt = [k for k in changed if not rows[k]["passed"] and scored["greedy"][k]["passed"]]
            entry["against_greedy"] = dict(picks_that_differ=len(changed), help=len(helped), hurt=len(hurt), no_change_in_verdict=len(changed) - len(helped) - len(hurt),
                                           help_by_group=dict(collections.Counter(rows[k]["group"] for k in helped)), hurt_by_group=dict(collections.Counter(rows[k]["group"] for k in hurt)),
                                           hurt_names=dict(collections.Counter(by_id[k]["object_name"] for k in hurt)), help_names=dict(collections.Counter(by_id[k]["object_name"] for k in helped)))
        out["versions"][version] = entry
        d = entry["dev"]
        print(version, "| dev", " ".join(f"{g}={d[g]['percent']}" for g in d), "| dev2", " ".join(f"{g}={v['percent']}" for g, v in entry["dev2"].items()), "| pooled", entry["pooled_unseen"]["passes"]["percent"],
              entry["pooled_unseen"]["object_size_in_range"], entry["pooled_unseen"]["all_other_checks_pass"], "|", {k: v for k, v in entry.get("against_greedy", {}).items() if not k.endswith("names")})
    print(json.dumps(notes))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
