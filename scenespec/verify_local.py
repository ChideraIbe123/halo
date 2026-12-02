"""Check every answer of every task through stages 1 to 4 on this machine, with an installed MuJoCo. Same output
as scenespec/cloud/check_cpu.py::verify, for when the checks should not cost Modal credit.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.verify_local --tasks <tasks.jsonl> --sizes <sizes.json> --outputs <file>[,<file>] --out <verified.json>
"""
import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CHUNK = 10


def verify_chunk(job):
    from scenespec import checker, controller, geometry, simcheck      # noqa: PLC0415 - imported in the worker

    warnings.filterwarnings("ignore")
    menagerie, sizes = Path(job["menagerie"]), job["sizes"]
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, menagerie)      # noqa: E731
    stage4 = lambda spec, relation: controller.check_controller(spec, relation, menagerie)      # noqa: E731
    out = []
    for task, texts in job["items"]:
        contract = geometry.Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
        reason = geometry.unsupported_reason(contract, sizes)
        if reason is not None:
            out.append(dict(id=task["id"], unsupported=reason, answers=[]))
            continue
        reports = [checker.check_output(text, contract, sizes, sim=sim, controller=stage4) for text in texts]
        out.append(dict(id=task["id"], unsupported=None,
                        answers=[dict(stage1=r["stage1"], stage2=r["stage2"], stage3=r["stage3"], stage4=r["stage4"], passed=r["passed"], reason=r["reason"],
                                      stage4_unsupported=bool(r.get("stage4_unsupported")), stage4_failed=[k for k, v in (r.get("stage4_checks") or {}).items() if not v]) for r in reports]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tasks", "sizes", "outputs", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    generated = {}
    for file in args.outputs.split(","):
        generated.update(json.loads(Path(file).read_text())["outputs"])
    rows = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row["id"] in generated]
    sizes = json.loads(Path(args.sizes).read_text())
    work = [dict(menagerie=args.menagerie, sizes=sizes, items=[(t, [generated[t["id"]]["greedy"], *generated[t["id"]]["sampled"]]) for t in rows[k: k + CHUNK]]) for k in range(0, len(rows), CHUNK)]
    with ProcessPoolExecutor(args.workers) as pool:
        merged = [row for chunk in pool.map(verify_chunk, work) for row in chunk]
    Path(args.out).write_text(json.dumps(merged) + "\n")
    answers = [a for row in merged for a in row["answers"]]
    ok = lambda a: a["stage4"] is True or (a["stage4_unsupported"] and a["passed"])      # noqa: E731
    print(json.dumps(dict(tasks=len(merged), answers=len(answers), **{f"stage{k}": sum(a[f"stage{k}"] is True for a in answers) for k in (1, 2, 3, 4)},
                          answers_passing_all_judged_stages=sum(ok(a) for a in answers), tasks_with_a_pass=sum(any(ok(a) for a in row["answers"]) for row in merged))))


if __name__ == "__main__":
    main()
