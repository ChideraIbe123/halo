"""Report-only simulation on saved answers: sample several answers, drop those failing checks that need no reference
size, and pick the one whose object size is closest to a size estimate. No model is run.

- Filter (no reference sizes): valid JSON inside the bounds, the object fits the target, no overlap at the start,
  and stage 3 (MuJoCo compile and settle).
- Estimates: "hint" (the base model's context hint), "fewshot" (the object size the few-shot prompt wrote), and
  "median" (per sorted extent, the median of the hint, the few-shot size and the tuned model's greedy size).
- Pick: among candidates passing the filter, the smallest worst-case |log ratio| to the estimate over the three
  sorted extents. No candidate passes: the greedy answer. No estimate for a task: the first candidate that passes.
- "filter_only" is the first candidate that passes the filter.
Each pick is then scored by the full checker, reference sizes included, stages 1 to 3.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.select_sim --tasks <tasks> --sizes <sizes> --candidates <outputs.json> --hints <hints.json> \
        --fewshot <few-shot outputs.json>[,<more>] --group <all|unseen_object> --out <result.json>
"""
import argparse
import json
import math
import os
import statistics
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

VERSIONS = ("greedy", "filter_only", "hint", "fewshot", "median")


def filter_task(job):
    """[passes the reference-free filter] for each candidate text of one task, and each one's sorted object size."""
    from scenespec import geometry, simcheck      # noqa: PLC0415 - imported in the worker
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    warnings.filterwarnings("ignore")
    out = []
    for text in job["texts"]:
        try:
            spec = parse_spec(text)
        except SpecError:
            out.append((False, None))
            continue
        checks = geometry.check_geometry(spec, job["contract"], {"objects": {}, "targets": {}})      # empty references: only reference-free checks are read
        ok = checks["object_fits_target"] is True and checks["not_in_goal_at_start"] is True
        if ok:
            sim, _ = simcheck.check_sim(spec, job["contract"].relation, Path(job["menagerie"]))
            ok = all(sim.values())
        out.append((ok, sorted(spec.object.size_m)))
    return job["id"], out


def distance(size, estimate):
    return max(abs(math.log(a / b)) for a, b in zip(size, estimate))


def main():
    from scenespec.analysis.hint_check import hint_extents_m      # noqa: PLC0415
    from scenespec.geometry import Contract      # noqa: PLC0415
    from scenespec.prompt import clean_hint      # noqa: PLC0415
    from scenespec.run_pilot import score_tasks, summarize      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tasks", "sizes", "candidates", "hints", "fewshot", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--group", default="all", help="'all', or one bucket group such as unseen_object")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads(Path(args.sizes).read_text())
    tasks = [json.loads(line) for file in args.tasks.split(",") for line in Path(file).read_text().splitlines() if line.strip()]
    if args.group != "all":
        tasks = [t for t in tasks if t["bucket"] == f"eval_{args.group}"]
    generated = json.loads(Path(args.candidates).read_text())["outputs"]
    hints = json.loads(Path(args.hints).read_text())["outputs"]
    fewshot = {}
    for file in args.fewshot.split(","):
        fewshot.update(json.loads(Path(file).read_text())["outputs"])
    texts = {t["id"]: [generated[t["id"]]["greedy"], *generated[t["id"]]["sampled"]] for t in tasks}
    jobs = [dict(id=t["id"], texts=texts[t["id"]], contract=Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"]), menagerie=args.menagerie) for t in tasks]
    with ProcessPoolExecutor(10) as pool:
        filtered = dict(pool.map(filter_task, jobs, chunksize=4))
    picks, notes = {v: {} for v in VERSIONS}, dict(no_candidate_passes=0, no_hint=0, no_fewshot=0, pick_is_not_greedy={v: 0 for v in VERSIONS})
    for task in tasks:
        key, candidates = task["id"], filtered[task["id"]]
        passing = [k for k, (ok, _) in enumerate(candidates) if ok]
        hint = hint_extents_m(clean_hint(hints[key]["greedy"]))
        try:
            few = sorted(parse_spec(fewshot[key]["greedy"]).object.size_m)
        except SpecError:
            few = None
        greedy_size = candidates[0][1]
        parts = [e for e in (hint, few, greedy_size) if e]
        estimates = dict(hint=hint, fewshot=few, median=[statistics.median(e[k] for e in parts) for k in range(3)] if len(parts) >= 2 else None)
        notes["no_candidate_passes"] += not passing
        notes["no_hint"] += hint is None
        notes["no_fewshot"] += few is None
        for version in VERSIONS:
            if version == "greedy" or not passing:
                choice = 0
            elif version == "filter_only" or estimates[version] is None:
                choice = passing[0]
            else:
                choice = min(passing, key=lambda k: distance(candidates[k][1], estimates[version]))
            picks[version][key] = dict(greedy=texts[key][choice], sampled=[])
            notes["pick_is_not_greedy"][version] += choice != 0
    simcheck = __import__("scenespec.simcheck", fromlist=["check_sim"])
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))      # noqa: E731
    out = dict(tasks=len(tasks), candidates_per_task=len(next(iter(texts.values()))), notes=notes, versions={})
    for version in (*VERSIONS, "best_of_all"):
        if version == "best_of_all":          # the ceiling: any candidate passes the full checker
            rows = score_tasks(tasks, "best_of_k", sizes, generated={k: dict(greedy=v[0], sampled=v) for k, v in texts.items()}, sim=sim)
        else:
            rows = score_tasks(tasks, "greedy", sizes, generated=picks[version], sim=sim)
        rates = summarize(rows, version, "local mujoco", False)["rates"]
        out["versions"][version] = rates
        print(version, "|", " | ".join(f"{g} {r['passed']}/{r['scored']} {r['percent']} {r['interval95']}" for g, r in rates.items()))
    print(json.dumps(notes))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
