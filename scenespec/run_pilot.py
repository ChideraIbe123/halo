"""Run one method over a task file through the staged checker and write every stage's result per task.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.run_pilot --tasks scenespec/data/pilot_v0.jsonl --sizes scenespec/data/sizes_pilot_v0.json --method template --out <results.json>

Stage 3 runs when --menagerie (or SCENESPEC_MENAGERIE) points at the Menagerie robot models and mujoco imports.
"""
import argparse
import collections
import importlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

from scenespec.bootstrap import bootstrap_menagerie, bootstrap_mujoco

from scenespec.checker import check_output
from scenespec.geometry import STAGE4_UNSUPPORTED_OBJECTS, Contract, is_headline, unsupported_reason
from scenespec.lookup import lookup_spec
from scenespec.spec import SpecError, parse_spec
from scenespec.tasks.parse import parse
from scenespec.template import template_spec

METHODS = ("template", "lookup", "greedy", "best_of_k", "hybrid")
HEADLINE = {"eval_unseen_object": "unseen_object", "eval_unseen_pair": "unseen_pair", "eval_seen": "seen_object", "train": "seen_object"}



CAUSE = {"object_size_plausible": "size", "target_size_plausible": "size", "object_fits_target": "fit", "graspable_width": "fit", "not_in_goal_at_start": "overlap",
         "kind_matches_relation": "json"}


def failure_causes(row):
    """The causes of one failed task: size, fit, overlap, reach, json or sim. A task can have several."""
    reason = row["reason"]
    if reason.startswith("stage1:"):
        return ["reach"] if reason == "stage1:out_of_bounds" and "xy_m" in row.get("detail", "") else ["json"]
    if reason.startswith("stage3:"):
        return ["sim"]
    return sorted({CAUSE[name] for name, ok in row["checks"].items() if ok is not True and name in CAUSE})


def wilson(passed, total):
    """95 percent Wilson interval for a pass rate, as percentages."""
    if total == 0:
        return None
    z, p = 1.96, passed / total
    centre, half = (p + z * z / (2 * total)) / (1 + z * z / total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [round(100 * max(0.0, centre - half), 1), round(100 * min(1.0, centre + half), 1)]


def against_reference(output, contract, sizes):
    """The spec's sizes beside the reference ranges, for reading a failure: who is wrong, the method or the reference?"""
    try:
        spec = parse_spec(output)
    except SpecError:
        return None
    ref, target = sizes["objects"][contract.object_name], sizes["targets"][contract.target_name]
    return dict(object_sorted_m=sorted(spec.object.size_m), object_reference_low=ref["low"], object_reference_high=ref["high"],
                target_half_m=spec.target.half_m, target_half_reference=target["half_m"], target_height_m=spec.target.height_m, target_height_reference=target["height_m"])


def score_tasks(tasks, method, sizes, table=None, generated=None, sim=None, controller=None):
    """One result row per task for a method. Rows of unsupported tasks carry only the reason."""
    results = []
    for task in tasks:
        contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
        override = sizes.get("task_overrides", {}).get(task["text"], {})      # single sentences the review settled by hand
        row = dict(id=task["id"], bucket=task["bucket"], group=HEADLINE[task["bucket"]], text=task["text"],
                   unsupported=parse(task["text"]).reason or override.get("unsupported") or unsupported_reason(contract, sizes),
                   headline=override.get("headline", is_headline(contract, sizes)))
        if row["unsupported"] is None:
            if method == "hybrid":
                # the lookup where the object name is in the training table, the model's one try otherwise
                known = task["object_name"] in table["objects"]
                candidates = [lookup_spec(task["text"], table)] if known else [generated[task["id"]]["greedy"]]
                row["hybrid_source"] = "lookup" if known else "model"
            elif method == "template":
                candidates = [template_spec(task["text"])]
            elif method == "lookup":
                candidates = [lookup_spec(task["text"], table)]
            else:
                answer = generated[task["id"]]
                candidates = [answer["greedy"]] if method == "greedy" else answer["sampled"]
            # best of k: the first candidate that passes, else the first one, so its failure is what gets shown
            reports = [check_output(c, contract, sizes, sim=sim, controller=controller) for c in candidates]
            best = next((k for k, r in enumerate(reports) if r["passed"]), 0)
            row["output"], row["tries"], row["tries_passed"] = candidates[best], len(candidates), sum(r["passed"] for r in reports)
            row.update({k: reports[best][k] for k in ("stage1", "stage2", "stage3", "stage4", "passed", "reason", "checks")})
            # stage 4 for "best of k" asks whether any try passes all four stages, not only the one shown
            row["tries_passed_stage4"] = sum(r["stage4"] is True for r in reports)
            row["stage4_supported"] = task["object_name"] not in STAGE4_UNSUPPORTED_OBJECTS
            row["stage4_any"] = None if controller is None or not row["stage4_supported"] else row["tries_passed_stage4"] > 0
            row["stage4_checks"] = reports[best].get("stage4_checks")
            row["detail"] = reports[best].get("detail", "")
            row["causes"] = [] if row["passed"] else failure_causes(row)
            row["against_reference"] = against_reference(candidates[best], contract, sizes)
        results.append(row)
    return results


def summarize(results, method, stage3_note, stage4_ran):
    """The summary of a method's rows: counts per stage, rates with intervals per bucket, failure causes."""
    scored = [r for r in results if r["unsupported"] is None]
    count = lambda key, rows: sum(r[key] is True for r in rows)      # noqa: E731
    groups = collections.defaultdict(list)
    for r in scored:
        groups[r["group"]].append(r)
    every = [("all", scored), *sorted(groups.items())]
    rate = lambda key, rows: dict(passed=count(key, rows), scored=len(rows), percent=round(100 * count(key, rows) / len(rows), 1), interval95=wilson(count(key, rows), len(rows)))      # noqa: E731
    summary = dict(method=method, tasks=len(results), unsupported=dict(collections.Counter(r["unsupported"] for r in results if r["unsupported"])), scored=len(scored),
                   stage3_ran=any(r["stage3"] is not None for r in scored), stage3_note=stage3_note, **{k: count(k, scored) for k in ("stage1", "stage2", "stage3", "passed")},
                   by_group={g: dict(scored=len(rows), stage2=count("stage2", rows), passed=count("passed", rows)) for g, rows in sorted(groups.items())},
                   headline={g: dict(scored=sum(r["headline"] for r in rows), passed=sum(r["headline"] and r["passed"] is True for r in rows)) for g, rows in sorted(groups.items())},
                   rates={g: rate("passed", rows) for g, rows in every},
                   failure_causes={g: dict(collections.Counter(c for r in rows if not r["passed"] for c in r["causes"]).most_common()) for g, rows in every},
                   stage2_checks={name: dict(collections.Counter(str(r["checks"].get(name)) for r in scored if name in r["checks"]))
                                  for name in ("kind_matches_relation", "graspable_width", "object_fits_target", "not_in_goal_at_start", "object_size_plausible", "target_size_plausible")})
    if stage4_ran:
        # stage 4 is its own column: a task counts when some try passes all four stages (the one try, for one-try methods)
        judged = lambda rows: [r for r in rows if r["stage4_supported"]]      # noqa: E731
        summary["stage4"] = dict(rates={g: rate("stage4_any", judged(rows)) for g, rows in every}, tasks_without_a_stage4_verdict=len(scored) - len(judged(scored)),
                                 failed_checks=dict(collections.Counter(name for r in scored if r["stage4"] is False for name, ok in (r["stage4_checks"] or {}).items() if not ok).most_common()),
                                 passed_stage3_but_not_stage4=sum(r["passed"] is True and r["stage4_any"] is False for r in scored))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--table", help="size table for the lookup method")
    ap.add_argument("--outputs", help="model outputs from scenespec/cloud/gemma_infer.py, for the greedy and best_of_k methods")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    ap.add_argument("--bootstrap_mujoco", action="store_true",
                    help="fetch pinned MuJoCo wheels and the Menagerie models into a temp folder and run stage 3; on failure fall back to stages 1 and 2")
    ap.add_argument("--stage4", action="store_true", help="also run the pick-and-place controller on every answer that passes stage 3, reported as its own column")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sizes = json.loads(Path(args.sizes).read_text())
    sim, controller, stage3_note = None, None, "not requested"
    if args.bootstrap_mujoco and not args.menagerie:
        try:
            folder = tempfile.mkdtemp(prefix="scenespec_")
            mujoco_report = bootstrap_mujoco(folder)
            args.menagerie = bootstrap_menagerie(folder)["root"]
            stage3_note = f"bootstrapped mujoco {mujoco_report['mujoco']} in {mujoco_report['seconds']} s"
        except Exception as error:      # any failure here means "no simulator": say so and score stages 1 and 2
            stage3_note = f"bootstrap failed, stages 1 and 2 only: {type(error).__name__}: {error}"
            print(stage3_note, file=sys.stderr)
    elif args.menagerie:
        stage3_note = "local mujoco"
    if args.menagerie:
        simcheck = importlib.import_module("scenespec.simcheck")      # needs mujoco; stages 1 and 2 must run without it
        sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))      # noqa: E731
        if args.stage4:
            stage4 = importlib.import_module("scenespec.controller")
            controller = lambda spec, relation: stage4.check_controller(spec, relation, Path(args.menagerie))      # noqa: E731
    table = json.loads(Path(args.table).read_text()) if args.method in ("lookup", "hybrid") else None
    generated = json.loads(Path(args.outputs).read_text())["outputs"] if args.method in ("greedy", "best_of_k", "hybrid") else None
    with open(args.tasks) as f:
        tasks = [json.loads(line) for line in f]
    results = score_tasks(tasks, args.method, sizes, table, generated, sim, controller)
    summary = summarize(results, args.method, stage3_note, controller is not None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(summary=summary, results=results), indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    for r in results:
        print(r["id"][-2:], r["group"], f"UNSUPPORTED {r['unsupported']}" if r["unsupported"] else ("PASS" if r["passed"] else f"FAIL {r['reason']}"), "|", r["text"])
        if r["unsupported"] is None and not r["passed"]:
            v = r["against_reference"]
            print("     output:", r["output"][:300].replace("\n", " "))
            if v:
                print(f"     object {v['object_sorted_m']} vs reference {v['object_reference_low']} to {v['object_reference_high']}")
                print(f"     target half {v['target_half_m']} vs {v['target_half_reference']}, height {v['target_height_m']} vs {v['target_height_reference']}")


if __name__ == "__main__":
    main()
