"""Score several saved sets of greedy answers on all 257 dev tasks, exactly as compare_models does for two, and
write one table: dev by bucket, second dev, pooled 257, the pooled unseen names split into "object size in range"
and "all other checks pass", and per unseen name. With --tolerances, also the report-only side analysis: the same
answers checked with the object and target ranges widened by each tolerance. The official tolerance is zero.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.compare_many --models v3u=<file> v5=<file> --out <result.json> [--tolerances 0.1,0.2,0.35 --tolerance_models v3u,v5]
"""
import argparse
import collections
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.variants import DATA, report, score


def tolerance_chunk(job):
    from scenespec import geometry, run_pilot, simcheck      # noqa: PLC0415 - each worker sets its own tolerance

    warnings.filterwarnings("ignore")
    geometry.SIZE_TOLERANCE = job["tolerance"]
    menagerie = Path(job["menagerie"])
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, menagerie)      # noqa: E731
    return run_pilot.score_tasks(job["tasks"], "greedy", job["sizes"], generated=job["generated"], sim=sim)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True, help="label=answer file[,answer file]; the first is the one the others are compared with")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tolerances", default="")
    ap.add_argument("--tolerance_models", default="")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    answers = {}
    for item in args.models:
        label, files = item.split("=")
        merged = {}
        for file in files.split(","):
            merged.update(json.loads(Path(file).read_text())["outputs"])
        answers[label] = {t["id"]: dict(greedy=merged[t["id"]]["greedy"], sampled=[]) for t in tasks}
    first = next(iter(answers))
    scored = {("greedy" if label == first else label): score(tasks, generated, sizes, args.menagerie) for label, generated in answers.items()}
    out = report(scored, {label: [t["id"] for t in tasks if answers[label][t["id"]]["greedy"] != answers[first][t["id"]]["greedy"]] for label in answers if label != first}, tasks)
    out[first] = out.pop("greedy")
    scored[first] = scored.pop("greedy")
    names = collections.defaultdict(list)
    for task in tasks:
        if scored[first][task["id"]]["group"] == "unseen_object":
            names[task["object_name"]].append(task["id"])
    for label, rows in scored.items():
        pooled = [rows[i] for ids in names.values() for i in ids]
        out[label]["pooled_257"] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows))
        out[label]["pooled_unseen"]["counts"] = dict(tasks=len(pooled), size_in_range=sum(split(r)[0] for r in pooled), other_checks_pass=sum(split(r)[1] for r in pooled))
    out["unseen_names"] = {name: dict(tasks=len(ids), **{label: dict(passed=sum(rows[i]["passed"] is True for i in ids), size_in_range=sum(split(rows[i])[0] for i in ids)) for label, rows in scored.items()})
                           for name, ids in sorted(names.items())}
    if args.tolerances:
        unseen = [t for t in tasks if scored[first][t["id"]]["group"] == "unseen_object"]
        table = {}
        for label in args.tolerance_models.split(","):
            for tolerance in [0.0] + [float(v) for v in args.tolerances.split(",")]:
                jobs = [dict(tolerance=tolerance, tasks=tasks[k: k + 12], sizes=sizes, generated=answers[label], menagerie=args.menagerie) for k in range(0, len(tasks), 12)]
                with ProcessPoolExecutor(10) as pool:
                    rows = {row["id"]: row for chunk in pool.map(tolerance_chunk, jobs) for row in chunk}
                ok = [r for r in rows.values() if r["unsupported"] is None]
                pooled = [rows[t["id"]] for t in unseen if rows[t["id"]]["unsupported"] is None]
                table.setdefault(label, {})[f"{tolerance:.2f}"] = dict(scored=len(ok), passed_257=sum(r["passed"] is True for r in ok), unseen_tasks=len(pooled), unseen_passed=sum(r["passed"] is True for r in pooled),
                                                                       unseen_size_in_range=sum(split(r)[0] for r in pooled), unseen_size_misses=sum(not split(r)[0] for r in pooled))
        out["tolerance_report_only"] = dict(note="Report only. The official size tolerance is 0. Object and target ranges are widened by the tolerance on both sides; stages 1 to 3.", models=table)
    out["models"] = {item.split("=")[0]: item.split("=")[1] for item in args.models}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for label in scored:
        e = out[label]
        print(label, "| dev", " ".join(f"{g}={x['passed']}/{x['percent']} {x['interval95']}" for g, x in e["dev"].items()), "| dev2", e["dev2"]["all"]["passed"], e["dev2"]["all"]["percent"], "| 257:", e["pooled_257"]["passed"],
              "| unseen", e["pooled_unseen"]["passes"]["passed"], e["pooled_unseen"]["object_size_in_range"], e["pooled_unseen"]["all_other_checks_pass"], e["pooled_unseen"]["counts"], "| s4", e["stage4"]["dev"]["percent"], e["stage4"]["dev2"]["percent"],
              "|", {k: v for k, v in e.get("against_greedy", {}).items() if k in ("answers_that_differ", "help", "hurt")})
    for label, by in out.get("tolerance_report_only", {}).get("models", {}).items():
        print(label, by)


if __name__ == "__main__":
    main()
