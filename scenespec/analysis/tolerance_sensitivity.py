"""Report-only: pass rates of every dev method at several size tolerances. The official setting stays zero.

    python -m scenespec.analysis.tolerance_sensitivity --jobs scenespec/data/stage4_jobs_dev_v0_strict3.json --tasks scenespec/data/dev_v0.jsonl \
        --sizes scenespec/data/sizes_v3_reviewed.json --menagerie <menagerie> --out scenespec/results/dev_v0_tolerance_sensitivity.json
"""
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TOLERANCES = (0.0, 0.05, 0.10, 0.15)


def one(job):
    from scenespec import geometry, run_pilot, simcheck      # noqa: PLC0415 - each worker sets its own tolerance

    warnings.filterwarnings("ignore")
    geometry.SIZE_TOLERANCE = job["tolerance"]
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(job["menagerie"]))      # noqa: E731
    rows = run_pilot.score_tasks(job["tasks"], job["method"], job["sizes"], job["table"], job["generated"], sim)
    rates = run_pilot.summarize(rows, job["method"], "local mujoco", False)["rates"]
    return job["name"], job["tolerance"], {g: r["percent"] for g, r in rates.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("jobs", "tasks", "sizes", "menagerie", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    sizes, work = json.loads(Path(args.sizes).read_text()), []
    for job in json.loads(Path(args.jobs).read_text()):
        generated = json.loads(Path(job["outputs"]).read_text())["outputs"] if job.get("outputs") else None
        table = json.loads(Path(job["table"]).read_text()) if job.get("table") else None
        work += [dict(name=job["name"], method=job["method"], tolerance=t, tasks=tasks, sizes=sizes, table=table, generated=generated, menagerie=args.menagerie) for t in TOLERANCES]
    out = {}
    with ProcessPoolExecutor(10) as pool:
        for name, tolerance, rates in pool.map(one, work):
            out.setdefault(name, {})[f"{tolerance:.2f}"] = rates
    Path(args.out).write_text(json.dumps(dict(note="Report only. The official size tolerance is 0. Percent passing stages 1 to 3.", tolerances=TOLERANCES, methods=out), indent=1) + "\n")
    for name, by in out.items():
        print(name, "|", " | ".join("/".join(f"{by[f'{t:.2f}'][g]:.1f}" for t in TOLERANCES) for g in ("all", "seen_object", "unseen_object", "unseen_pair")))


if __name__ == "__main__":
    main()
