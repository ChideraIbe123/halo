"""Build a training set from several proposers' verified answers: up to K distinct passing specs per task.

An answer is kept when it passes every stage the checker can judge it on: stages 1 to 4, or stages 1 to 3 for an
object stage 4 gives no verdict on. Verification is done beforehand by scenespec/cloud/check_cpu.py::verify.
Every row records which proposer wrote it.

    python -m scenespec.build_training_set_v2 --tasks scenespec/data/train_v1.jsonl --proposers <proposers.json> --never_train <dev> <test> <pilot> --out scenespec/data/sft_v2
"""
import argparse
import collections
import json
import statistics
from pathlib import Path

from scenespec.prompt import build_prompt
from scenespec.spec import dump_spec, parse_spec

MAX_PER_TASK = 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--proposers", required=True, help='JSON list of {"name", "generated_with", "outputs": [files], "verified": file}, in order of preference')
    ap.add_argument("--never_train", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", choices=("all", "1-3"), default="all", help="'1-3' keeps an answer that passes stages 1 to 3 whatever stage 4 says, and records stage 4 on the row")
    args = ap.parse_args()
    forbidden = {json.loads(line)["text"] for file in args.never_train for line in Path(file).read_text().splitlines() if line.strip()}
    tasks = {json.loads(line)["id"]: json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()}
    if any(t["text"] in forbidden for t in tasks.values()):
        raise SystemExit("a training task is in a never-train file")
    proposers = json.loads(Path(args.proposers).read_text())
    passing = collections.defaultdict(dict)        # task id -> {proposer: [distinct canonical specs]}
    stats, stage4 = {}, {}
    for proposer in proposers:
        generated = {}
        for file in proposer["outputs"]:
            generated.update(json.loads(Path(file).read_text())["outputs"])
        answers = passed = 0
        tasks_with_pass = set()
        for row in json.loads(Path(proposer["verified"]).read_text()):
            texts = [generated[row["id"]]["greedy"], *generated[row["id"]]["sampled"]]
            for text, verdict in zip(texts, row["answers"]):
                answers += 1
                through4 = verdict["stage4"] is True or (verdict["stage4_unsupported"] and verdict["passed"])
                if through4 or (args.stages == "1-3" and verdict["passed"]):
                    passed += 1
                    tasks_with_pass.add(row["id"])
                    spec = dump_spec(parse_spec(text))
                    kept = passing[row["id"]].setdefault(proposer["name"], [])
                    if spec not in kept:
                        kept.append(spec)
                        stage4[(row["id"], spec)] = verdict["stage4"]
        stats[proposer["name"]] = dict(generated_with=proposer["generated_with"], tasks=len({r["id"] for r in json.loads(Path(proposer["verified"]).read_text())}), answers=answers,
                                       answers_passed=passed, tasks_with_a_pass=len(tasks_with_pass))
    rows = []
    for task_id, by_proposer in passing.items():
        chosen, seen = [], set()
        for k in range(MAX_PER_TASK):                      # round robin over proposers, so a task's rows come from different ones where possible
            for proposer in proposers:
                specs = by_proposer.get(proposer["name"], [])
                if k < len(specs) and specs[k] not in seen and len(chosen) < MAX_PER_TASK:
                    seen.add(specs[k])
                    chosen.append((proposer["name"], specs[k]))
        rows.extend(dict(task=tasks[task_id], proposer=name, spec=json.loads(spec), stage4=stage4[(task_id, spec)]) for name, spec in chosen)
    stem = Path(args.out)
    with open(f"{stem}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["task"]["text"], row["task"]["contract"])}, {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
    with open(f"{stem}_verified.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(dict(id=row["task"]["id"], text=row["task"]["text"], contract=row["task"]["contract"], object_name=row["task"]["object_name"], target_name=row["task"]["target_name"],
                                    proposer=row["proposer"], spec=row["spec"],
                                    **({"stage4": row["stage4"]} if args.stages == "1-3" else {}))) + "\n")
    objects, targets = collections.defaultdict(list), collections.defaultdict(list)
    for row in rows:
        objects[row["task"]["object_name"]].append(sorted(row["spec"]["object"]["size_m"]))
        targets[row["task"]["target_name"]].append((row["spec"]["target"]["half_m"], row["spec"]["target"]["height_m"]))
    median = lambda values: [round(statistics.median(column), 4) for column in zip(*values)]      # noqa: E731
    Path(f"{stem}_lookup.json").write_text(json.dumps(dict(name=f"{stem.name}_lookup", note="Per name, the median of the verified training specs. Object extents are sorted ascending.",
                                                           objects={n: dict(size=median(v), specs=len(v)) for n, v in sorted(objects.items())},
                                                           targets={n: dict(half_m=median(v)[0], height_m=median(v)[1], specs=len(v)) for n, v in sorted(targets.items())}), indent=1) + "\n")
    summary = dict(rows=len(rows), tasks_with_rows=len(passing), tasks=len(tasks), rows_by_proposer=dict(collections.Counter(r["proposer"] for r in rows).most_common()),
                   rows_per_task=dict(collections.Counter(collections.Counter(r["task"]["id"] for r in rows).values())), proposers=stats,
                   generated_with=sorted({g for p in proposers for g in p["generated_with"]}),
                   rows_by_object=dict(collections.Counter(r["task"]["object_name"] for r in rows).most_common(15)),
                   stood_on_end_rows=sum(r["task"]["contract"]["relation"] == "in" and r["spec"]["object"]["size_m"][2] >= 3 * max(r["spec"]["object"]["size_m"][:2]) for r in rows))
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
