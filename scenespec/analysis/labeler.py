"""Report-only: can several size estimates label an object's size without a manual review? Saved answers only.

Estimates of the sorted object size per task: the teacher's answer, the few-shot prompt's answer, the base model's
context hint, and the tuned model's own answer. Two rules:
- median: per sorted extent, the median of the estimates (at least 3 must be readable).
- agree(t): accept only when at least 3 estimates agree pairwise within t on every sorted extent (ratio at most
  1 + t); the label is the per-extent median of the largest agreeing group.
A label is "inside" when all three extents lie in the reviewed range of the object's name.

    python -m scenespec.analysis.labeler --out scenespec/results/labeler_check_v0.json
"""
import argparse
import collections
import itertools
import json
import statistics
from pathlib import Path

from scenespec.analysis.hint_check import hint_extents_m
from scenespec.prompt import clean_hint
from scenespec.spec import SpecError, parse_spec

DATA, RESULTS = Path(__file__).parents[1] / "data", Path(__file__).parents[1] / "results"
TOLERANCES = (0.15, 0.25, 0.35, 0.50)


def written(text):
    try:
        return sorted(parse_spec(text).object.size_m)
    except (SpecError, TypeError):
        return None


def median_label(estimates):
    usable = [e for e in estimates if e]
    return [statistics.median(e[k] for e in usable) for k in range(3)] if len(usable) >= 3 else None


def agree_label(estimates, tolerance):
    usable = [e for e in estimates if e]
    close = lambda a, b: all(max(x, y) / min(x, y) <= 1 + tolerance for x, y in zip(a, b))      # noqa: E731
    for size in range(len(usable), 2, -1):
        for group in itertools.combinations(usable, size):
            if all(close(a, b) for a, b in itertools.combinations(group, 2)):
                return [statistics.median(e[k] for e in group) for k in range(3)]
    return None


def measure(rows, sizes):
    """Per rule: coverage and share inside the range over tasks, and per name."""
    out = {}
    rules = {"median": median_label, **{f"agree_{int(t * 100)}": (lambda e, t=t: agree_label(e, t)) for t in TOLERANCES}}
    singles = {name: (lambda e, k=k: e[k]) for k, name in enumerate(("teacher", "fewshot", "hint", "tuned"))}
    for rule, label in {**singles, **rules}.items():
        by_name, accepted, inside = collections.defaultdict(lambda: [0, 0, 0]), 0, 0
        for row in rows:
            ref, value = sizes[row["name"]], label(row["estimates"])
            ok = value is not None and all(lo <= v <= hi for v, lo, hi in zip(value, ref["low"], ref["high"]))
            accepted += value is not None
            inside += ok
            entry = by_name[row["name"]]
            entry[0] += 1
            entry[1] += value is not None
            entry[2] += ok
        out[rule] = dict(tasks=len(rows), accepted=accepted, coverage_percent=round(100 * accepted / len(rows), 1), inside=inside,
                         inside_of_accepted_percent=round(100 * inside / accepted, 1) if accepted else None, names=len(by_name),
                         names_with_a_label=sum(v[1] > 0 for v in by_name.values()), names_all_accepted_inside=sum(v[1] > 0 and v[2] == v[1] for v in by_name.values()),
                         names_no_accepted_inside=sum(v[1] > 0 and v[2] == 0 for v in by_name.values()), by_name={n: dict(tasks=v[0], accepted=v[1], inside=v[2]) for n, v in sorted(by_name.items())})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["objects"]
    load = lambda name: json.loads((RESULTS / name).read_text())["outputs"]      # noqa: E731
    hints = load("gemma_base_hints_v1_all.json")
    hint = lambda key: hint_extents_m(clean_hint(hints[key]["greedy"])) if key in hints else None      # noqa: E731
    # the 26 unseen names: all four estimates exist for every task
    teacher = {**load("teacher_gpt-6.2-sol_dev_v0_outputs.json"), **load("teacher_gpt-6.2-sol_dev2_v0_outputs.json")}
    fewshot = {**load("gemma_base_fewshot_dev_v0_outputs.json"), **load("gemma_base_fewshot_v0_dev2_v0_outputs.json")}
    tuned = load("gemma_sft_v3_dev_v0_plus_dev2_samples5_outputs.json")
    unseen = [json.loads(line) for line in (DATA / "unseen_pooled_v0.jsonl").read_text().splitlines() if line.strip()]
    rows_unseen = [dict(id=t["id"], name=t["object_name"], estimates=[written(teacher[t["id"]]["greedy"]), written(fewshot[t["id"]]["greedy"]), hint(t["id"]), written(tuned[t["id"]]["greedy"])]) for t in unseen]
    # training names: only the teacher and the hint exist for every task; the few-shot prompt and a tuned model that never
    # saw the name (v2, for the 107 new names) were run only on tasks where the teacher had failed, a biased subset
    teacher_train = {**load("teacher_gpt-6.2-sol_train_v1_outputs.json"), **load("teacher_gpt-6.2-sol_train_v3_new_outputs.json")}
    fewshot_train = {**load("gemma_base_fewshot_v1_train_v2_part0.json"), **load("gemma_base_fewshot_v1_train_v2_part140.json"), **load("gemma_base_fewshot_v1_train_v3_new.json")}
    v2_new = load("gemma_sft_v2_train_v3_new.json")
    train = [json.loads(line) for line in (DATA / "hint_tasks_v4.jsonl").read_text().splitlines() if json.loads(line)["bucket"] == "train"]
    rows_train_two = [dict(id=t["id"], name=t["object_name"], estimates=[written(teacher_train.get(t["id"], {}).get("greedy")), None, hint(t["id"]), None]) for t in train]
    rows_train_biased = [dict(id=t["id"], name=t["object_name"], estimates=[written(teacher_train[t["id"]]["greedy"]), written(fewshot_train[t["id"]]["greedy"]), hint(t["id"]), written(v2_new[t["id"]]["greedy"])])
                         for t in train if t["id"] in v2_new and t["id"] in fewshot_train]
    out = dict(unseen_26_names=measure(rows_unseen, sizes), training_names_teacher_and_hint_only=measure(rows_train_two, sizes),
               training_new_names_biased_subset=dict(note="tasks where the first teacher answers all failed the checker; four estimates: teacher, few-shot, hint, tuned v2 (which never trained on these names)",
                                                     **measure(rows_train_biased, sizes)))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for part, rules in out.items():
        print("==", part)
        for rule, v in rules.items():
            if isinstance(v, dict):
                print(f"  {rule}: tasks {v['tasks']} accepted {v['accepted']} ({v['coverage_percent']}%) inside {v['inside']} ({v['inside_of_accepted_percent']}% of accepted) | names {v['names']} with a label {v['names_with_a_label']} "
                      f"all inside {v['names_all_accepted_inside']} none inside {v['names_no_accepted_inside']}")


if __name__ == "__main__":
    main()
