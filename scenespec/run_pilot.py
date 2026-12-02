"""Run one method over a task file through the staged checker and write every stage's result per task.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.run_pilot --tasks scenespec/data/pilot_v0.jsonl --sizes scenespec/data/sizes_pilot_v0.json --method template --out <results.json>

Stage 3 runs when --menagerie (or SCENESPEC_MENAGERIE) points at the Menagerie robot models and mujoco imports.
"""
import argparse
import collections
import importlib
import json
import os
from pathlib import Path

from scenespec.checker import check_output
from scenespec.geometry import Contract, unsupported_reason
from scenespec.lookup import lookup_spec
from scenespec.template import template_spec

METHODS = ("template", "lookup")
HEADLINE = {"eval_unseen_object": "unseen_object", "eval_unseen_pair": "unseen_pair", "eval_seen": "seen_object", "train": "seen_object"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--table", help="size table for the lookup method")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sizes = json.loads(Path(args.sizes).read_text())
    sim = None
    if args.menagerie:
        simcheck = importlib.import_module("scenespec.simcheck")      # needs mujoco; stages 1 and 2 must run without it
        sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))      # noqa: E731
    table = json.loads(Path(args.table).read_text()) if args.method == "lookup" else None
    results = []
    with open(args.tasks) as f:
        for line in f:
            task = json.loads(line)
            contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
            row = dict(id=task["id"], bucket=task["bucket"], group=HEADLINE[task["bucket"]], text=task["text"], unsupported=unsupported_reason(contract, sizes))
            if row["unsupported"] is None:
                row["output"] = template_spec(task["text"]) if args.method == "template" else lookup_spec(task["text"], table)
                report = check_output(row["output"], contract, sizes, sim=sim)
                row.update({k: report[k] for k in ("stage1", "stage2", "stage3", "passed", "reason", "checks")})
            results.append(row)
    scored = [r for r in results if r["unsupported"] is None]
    count = lambda key, rows: sum(r[key] is True for r in rows)      # noqa: E731
    groups = collections.defaultdict(list)
    for r in scored:
        groups[r["group"]].append(r)
    summary = dict(method=args.method, tasks=len(results), unsupported=dict(collections.Counter(r["unsupported"] for r in results if r["unsupported"])), scored=len(scored),
                   stage3_ran=sim is not None, **{k: count(k, scored) for k in ("stage1", "stage2", "stage3", "passed")},
                   by_group={g: dict(scored=len(rows), stage2=count("stage2", rows), passed=count("passed", rows)) for g, rows in sorted(groups.items())},
                   stage2_checks={name: dict(collections.Counter(str(r["checks"].get(name)) for r in scored if name in r["checks"]))
                                  for name in ("kind_matches_relation", "graspable_width", "object_fits_target", "not_in_goal_at_start", "object_size_plausible", "target_size_plausible")})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(summary=summary, results=results), indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    for r in results:
        print(r["id"][-2:], r["group"], f"UNSUPPORTED {r['unsupported']}" if r["unsupported"] else ("PASS" if r["passed"] else f"FAIL {r['reason']}"), "|", r["text"])

if __name__ == "__main__":
    main()
