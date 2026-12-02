"""Keep the teacher's verified specs and write them as Halo SFT rows.

Every answer goes through checker stages 1 to 3. A task keeps its first answer that passes; a task with none is
dropped. The assistant turn is the spec in canonical form (scenespec.spec.dump_spec).

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.build_training_set --tasks scenespec/data/train_sample_v0.jsonl \
        --outputs <teacher outputs> --sizes scenespec/data/sizes_pilot_v0.json --out scenespec/data/sft_smoke_v0
"""
import argparse
import collections
import json
import multiprocessing
import os
import statistics
from pathlib import Path

from scenespec.checker import check_output
from scenespec.geometry import Contract, unsupported_reason
from scenespec.prompt import build_prompt
from scenespec.simcheck import check_sim
from scenespec.spec import dump_spec, parse_spec


def _verify(job):
    """One task's answers through stages 1 to 3, in a worker process."""
    task, texts, sizes, menagerie = job
    contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
    reason = unsupported_reason(contract, sizes)
    if reason is not None:
        return task, None, f"unsupported:{reason}"
    sim = lambda spec, relation: check_sim(spec, relation, Path(menagerie))      # noqa: E731
    return task, [check_output(text, contract, sizes, sim=sim) for text in texts], None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"), required=os.environ.get("SCENESPEC_MENAGERIE") is None)
    ap.add_argument("--never_train", nargs="*", default=[], help="task files (dev, test, pilot) whose labels must not become training rows")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True, help="path stem: writes <stem>.jsonl (SFT rows), <stem>_verified.jsonl and <stem>_lookup.json")
    args = ap.parse_args()
    sizes = json.loads(Path(args.sizes).read_text())
    teacher = json.loads(Path(args.outputs).read_text())
    forbidden = {json.loads(line)["text"] for file in args.never_train for line in Path(file).read_text().splitlines() if line.strip()}
    with open(args.tasks) as f:
        tasks = [json.loads(line) for line in f]
    leaked = [t["text"] for t in tasks if t["text"] in forbidden]
    if leaked:
        raise SystemExit(f"{len(leaked)} tasks are in a never-train file, for example {leaked[0]!r}")
    answers_of = lambda task: [teacher["outputs"][task["id"]]["greedy"], *teacher["outputs"][task["id"]]["sampled"]]      # noqa: E731
    kept, reasons, answers_passed, answers = [], collections.Counter(), 0, 0
    stage, causes = collections.Counter(), collections.Counter()
    with multiprocessing.Pool(args.workers) as pool:
        for task, reports, unsupported in pool.imap(_verify, [(t, answers_of(t), sizes, args.menagerie) for t in tasks], chunksize=8):
            if unsupported:
                reasons[unsupported] += 1
                continue
            answers += len(reports)
            answers_passed += sum(r["passed"] for r in reports)
            for name in ("stage1", "stage2", "stage3"):
                stage[name] += sum(r[name] is True for r in reports)
            first = next((k for k, r in enumerate(reports) if r["passed"]), None)
            if first is None:
                reasons[reports[0]["reason"]] += 1
                continue
            spec = parse_spec(answers_of(task)[first])
            kept.append(dict(task=task, spec=json.loads(dump_spec(spec)), answers_passed=sum(r["passed"] for r in reports)))
    stem = Path(args.out)
    with open(f"{stem}.jsonl", "w") as f:
        for row in kept:
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["task"]["text"], row["task"]["contract"])},
                                           {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
    with open(f"{stem}_verified.jsonl", "w") as f:
        for row in kept:
            f.write(json.dumps(dict(id=row["task"]["id"], text=row["task"]["text"], contract=row["task"]["contract"], object_name=row["task"]["object_name"],
                                    target_name=row["task"]["target_name"], spec=row["spec"], answers_passed=row["answers_passed"])) + "\n")
    # the training-set lookup baseline: per name, the median of the verified values
    objects, targets = collections.defaultdict(list), collections.defaultdict(list)
    for row in kept:
        objects[row["task"]["object_name"]].append(sorted(row["spec"]["object"]["size_m"]))
        targets[row["task"]["target_name"]].append((row["spec"]["target"]["half_m"], row["spec"]["target"]["height_m"]))
    median = lambda rows: [round(statistics.median(column), 4) for column in zip(*rows)]      # noqa: E731
    lookup = dict(name=f"{stem.name}_lookup", note="Per name, the median of the verified training specs. Object extents are sorted ascending.",
                  objects={n: dict(size=median(rows), specs=len(rows)) for n, rows in sorted(objects.items())},
                  targets={n: dict(half_m=median(rows)[0], height_m=median(rows)[1], specs=len(rows)) for n, rows in sorted(targets.items())})
    Path(f"{stem}_lookup.json").write_text(json.dumps(lookup, indent=1) + "\n")
    print(json.dumps(dict(teacher=f"{teacher['service']}: {teacher['model']}", tasks=len(tasks), tasks_kept=len(kept), answers=answers, answers_passed=answers_passed,
                          answers_passing_stage=dict(stage), dropped_first_answer_reason=dict(reasons.most_common()),
                          kept_per_object=dict(collections.Counter(r["task"]["object_name"] for r in kept).most_common()),
                          kept_per_target=dict(collections.Counter(r["task"]["target_name"] for r in kept).most_common())), indent=1))


if __name__ == "__main__":
    main()
