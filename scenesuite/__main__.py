"""The suite's steps for one task, from the repository root:

    python -m scenesuite tasks [--sample 6]                     tasks with a checked scene from the tuned Gemma model
    python -m scenesuite plan dev_v0_0145 [--key marker_in_mug]  the planner writes the plan (needs OPENAI_API_KEY)
    python -m scenesuite build marker_in_mug                     cases and checked scenes, from the plan
    modal run scenesuite/cloud.py::run --key marker_in_mug --policies better_s0,better_s1
    python -m scenesuite report marker_in_mug                    the verdict per condition and the weak regions

A second draw of the same plan, with fresh scenes, lets a report check itself:

    python -m scenesuite build marker_in_mug_draw2 --plan-from marker_in_mug --seed 20261212
    modal run scenesuite/cloud.py::run --key marker_in_mug_draw2 --policies better_s0,better_s1
    python -m scenesuite report marker_in_mug --second marker_in_mug_draw2

Each run keeps its files in scenesuite/runs/<key>/.
"""

import argparse
import random
import sys
from pathlib import Path

from scenesuite import breadth, build, check, compare, objects, plan, planted, regions, report, runs, scorecard, tasks

PLANNER_CAP_DOLLARS = 12.0


def list_tasks(args):
    rows = tasks.available()
    if args.sample:
        rows = random.Random(args.seed).sample(rows, args.sample)
    for r in rows:
        print(f"{r['id']}  {r['relation']:2}  {r['object_name'][:18]:18} {r['target_name'][:12]:12} {r['text']}")
    print(f"{len(rows)} tasks" + ("" if args.sample else " with a scene that passed the team's checker"))


def make_plan(args):
    task = tasks.load_task(args.task)[0]
    key = args.key or tasks.default_key(task)
    folder = runs.run_dir(key)
    findings = Path(args.findings).read_text(encoding="utf-8") if args.findings else None
    if args.no_planner:
        saved = plan.baseline_plan(key, args.task)
    else:
        saved = plan.ask_plan(
            key,
            args.task,
            runs.RUNS / "_planner_cache",
            runs.RUNS / "planner_ledger.json",
            PLANNER_CAP_DOLLARS,
            findings=findings,
            model=args.model,
            trial=build.trial_errors,
        )
    runs.write_json(folder / runs.PLAN, saved)
    print(
        f'{key}: "{task["text"]}" accepted {saved["accepted"]} after {len(saved["attempts"])} call(s), {saved["seconds"]:.0f} s, ${saved["dollars"]:.2f}'
    )
    for a in saved["attempts"]:
        if a["errors"]:
            print("   rejected for:", a["errors"][:8])
    for w in saved["warnings"]:
        print("   warning:", w)
    for f in saved["plan"].get("factors", []):
        how = f"sets {f.get('sets')}" if f.get("sets") else f"measure {f.get('measure')}"
        print(
            f"   [{str(f.get('family'))[:16]:16}] {str(f.get('name'))[:28]:28} {how[:58]:58} | "
            + " < ".join(str(lv.get("label"))[:16] for lv in f.get("levels", []))
        )
    for item in saved["plan"].get("not_applicable", []):
        print("   not applicable:", item.get("family"), "-", str(item.get("why"))[:140])
    if not saved["accepted"]:
        sys.exit(1)


def make_suite(args):
    folder = runs.run_dir(args.key)
    saved = runs.read_json(runs.run_dir(args.plan_from or args.key) / runs.PLAN)
    if not saved.get("accepted", True):
        sys.exit(f"{args.key}: the saved plan was not accepted: {saved['errors'][:5]}")
    size = build.scaled(args.scale) if args.scale != 1.0 else build.SIZE
    task_key = args.plan_from if args.plan_from and args.same_scenes else args.key
    suite_plan, records, scenes = build.build_suite(saved, task_key, seed=args.seed, size=size)
    summary = build.summary(suite_plan, records, size)
    problems = check.check_suite(task_key, saved, suite_plan, records, scenes, objects.load_library())
    runs.write_json(folder / runs.SUITE_PLAN, suite_plan)
    runs.write_jsonl(folder / runs.SCENES, scenes)
    made = dict(
        key=args.key,
        plan_run=args.plan_from or args.key,
        task_key=task_key,
        seed=args.seed,
        size=size,
        suite_sha256=report.suite_hash(records),
        summary=summary,
        independent_check_problems=len(problems),
    )
    runs.write_json(folder / runs.BUILD, made)
    short = "; ".join(f"{c['factor']} / {c['level']} ({c['built']} of {c['wanted']})" for c in summary["cells_short"])
    print(
        f"{args.key}: {summary['built']} scenes built from {summary['cases']} cases, {summary['built_by_kind']}; {summary['factors']} factors "
        f"({summary['standard_factors']} standard), {summary['cells']} cells; {summary['objects_used']} objects; not built: {summary['not_built']}; "
        f"cells short of scenes: {short or 'none'}; independent check: {len(problems)} problems"
    )
    if problems:
        sys.exit("the independent check found problems in the built suite:\n" + "\n".join(problems[:20]))


def make_report(args):
    only = set(args.policies.split(",")) if args.policies else None
    result = report.make(args.key, args.tag, only, args.second or None)
    name = f"report_{args.tag}" + (f"_{args.name}" if args.name else "")
    folder = runs.run_dir(args.key)
    runs.write_json(folder / f"{name}.json", result, indent=None)
    (folder / f"{name}.txt").write_text(report.text(result), encoding="utf-8")
    (folder / f"{name}_findings.txt").write_text(report.findings_text(result), encoding="utf-8")
    print(report.text(result))


def make_comparison(args):
    _, made, suite_plan, records = report.rebuilt(args.key)
    outcomes = runs.read_json(runs.run_dir(args.key) / f"outcomes_{args.tag}.json.gz")["rows"]
    result = compare.table(
        made["task_key"], suite_plan, records, outcomes, args.first.split(","), args.second.split(",")
    )
    folder = runs.run_dir(args.key)
    runs.write_json(folder / f"compare_{args.tag}_{args.name}.json", result)
    text = "\n".join(compare.lines(result)) + "\n"
    (folder / f"compare_{args.tag}_{args.name}.txt").write_text(text, encoding="utf-8")
    print(text)


def make_planted(args):
    result = {}
    for key in args.keys:
        _, made, suite_plan, records = report.rebuilt(key)
        outcomes = runs.read_json(runs.run_dir(key) / f"outcomes_{args.tag}.json.gz")["rows"]
        result[key] = planted.score(
            planted.pool_of_run(*regions.undisturbed(made["task_key"], suite_plan, records, outcomes))
        )
    if args.neutral:
        result["neutral"] = planted.score(
            planted.neutral_pool(runs.read_json(runs.run_dir("neutral") / f"outcomes_{args.tag}.json.gz")["rows"])
        )
    anywhere = planted.in_any_pool(list(result.values()))
    counts = {
        verdict: sum(v == verdict for v in anywhere.values())
        for verdict in ("found and named", "flagged, not named", "missed")
    }
    text = "".join(f"=== {name}\n" + "\n".join(planted.lines(scored)) + "\n\n" for name, scored in result.items())
    text += f"IN AT LEAST ONE OF THE {len(result)} POOLS: {counts}\n" + "".join(
        f"  {name:14} {verdict}\n" for name, verdict in anywhere.items()
    )
    runs.write_json(
        runs.RUNS / f"planted_{args.name}.json", dict(pools=result, in_any_pool=anywhere, counts=counts), indent=None
    )
    (runs.RUNS / f"planted_{args.name}.txt").write_text(text, encoding="utf-8")
    print(text)


def breadth_tasks(args):
    folder = runs.run_dir(args.key)
    kept, call = breadth.ask_tasks(
        args.n, runs.RUNS / "_planner_cache", runs.RUNS / "planner_ledger.json", PLANNER_CAP_DOLLARS, model=args.model
    )
    runs.write_json(folder / "tasks.json", dict(key=args.key, planner=call, groups=list(breadth.GROUPS), tasks=kept))
    print(call, {g: sum(t["group"] == g for t in kept) for g in breadth.GROUPS})


def breadth_report(args):
    result = breadth.report(args.key, args.tag, set(args.policies.split(",")) if args.policies else None)
    name = f"breadth_{args.tag}" + (f"_{args.name}" if args.name else "")
    text = "\n".join(breadth.lines(result)) + "\n"
    runs.write_json(runs.run_dir(args.key) / f"{name}.json", result, indent=None)
    (runs.run_dir(args.key) / f"{name}.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser(
        prog="python -m scenesuite", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("tasks", help="list the tasks a suite can be built for")
    p.add_argument("--sample", type=int, default=0, help="print this many tasks drawn at random")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=list_tasks)
    p = sub.add_parser("plan", help="ask the planner model for a test plan")
    p.add_argument("task", help="a development task id, or a task file of your own (scenesuite/tasks.py)")
    p.add_argument("--key", default="", help="the run's name (default: object, relation, target and the id's digits)")
    p.add_argument("--findings", default="", help="a text file with what an earlier round found, for a follow-up plan")
    p.add_argument("--model", default=plan.PLANNER)
    p.add_argument(
        "--no-planner",
        action="store_true",
        help="no model call: the standard conditions and a random pool of objects only",
    )
    p.set_defaults(run=make_plan)
    p = sub.add_parser("build", help="build the suite of a run from its plan")
    p.add_argument("key")
    p.add_argument("--seed", type=int, default=build.SEED, help="another seed gives fresh scenes from the same plan")
    p.add_argument("--scale", type=float, default=1.0, help="multiply the number of scenes in every group")
    p.add_argument("--plan-from", default="", help="copy the plan of this run first")
    p.add_argument("--same-scenes", action="store_true", help="with --plan-from: seed the cases as that run does")
    p.set_defaults(run=make_suite)
    p = sub.add_parser("report", help="the verdict table and weak regions of a run")
    p.add_argument("key")
    p.add_argument("--tag", default="main", help="which outcomes file (outcomes_<tag>.json.gz)")
    p.add_argument("--policies", default="", help="comma-separated names to pool; default all that ran")
    p.add_argument("--name", default="", help="a suffix for the report's file name")
    p.add_argument(
        "--second", default="", help="a second draw of the same plan (build <key2> --plan-from <key> --seed N)"
    )
    p.set_defaults(run=make_report)
    p = sub.add_parser("compare", help="two policies or groups of policies on the same scenes")
    p.add_argument("key")
    p.add_argument("--tag", default="main")
    p.add_argument("--first", required=True, help="comma-separated policy names")
    p.add_argument("--second", required=True, help="comma-separated policy names")
    p.add_argument("--name", required=True, help="a name for the comparison's files")
    p.set_defaults(run=make_comparison)
    p = sub.add_parser(
        "planted", help="score the planted-weakness recipes on runs whose outcomes hold all their policies"
    )
    p.add_argument("keys", nargs="+")
    p.add_argument("--tag", required=True)
    p.add_argument("--name", required=True, help="a name for the score's files")
    p.add_argument(
        "--neutral", action="store_true", help="add the pool of the team's two neutral tests (runs/neutral)"
    )
    p.set_defaults(run=make_planted)
    p = sub.add_parser(
        "breadth-tasks",
        help="the planner writes many different task sentences (then: modal run scenesuite/gemma.py::breadth --key KEY)",
    )
    p.add_argument("key")
    p.add_argument("--n", type=int, default=240)
    p.add_argument("--model", default=plan.PLANNER)
    p.set_defaults(run=breadth_tasks)
    p = sub.add_parser("breadth-report", help="which kinds of task a policy can do, over scenes the tuned model wrote")
    p.add_argument("key")
    p.add_argument("--tag", default="main")
    p.add_argument("--policies", default="")
    p.add_argument("--name", default="")
    p.set_defaults(run=breadth_report)
    p = sub.add_parser("scorecard", help="every example run side by side, from the reports already written")
    p.add_argument("--tag", default="main")
    p.set_defaults(run=lambda a: print(scorecard.make(a.tag)))
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
