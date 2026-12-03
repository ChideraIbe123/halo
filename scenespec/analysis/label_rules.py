"""Report-only: three labeling rules on names with a reviewed range. Saved answers only; nothing is called.

Per name, each of four sources (teacher, few-shot prompt, context hint, a tuned model that never trained on the
name where one exists) gives one estimate: the per-extent median of its readable answers over the name's tasks.
- three_of_four: at least 3 estimates agree pairwise within 50 percent; label = median of the largest group.
- three_of_four_with_teacher: the same, and the teacher must be in the group.
- teacher_plus_one: the teacher and every source within 50 percent of the teacher, at least one; label = their median.
A label is inside when all three sorted extents lie in the reviewed range.

    python -m scenespec.analysis.label_rules --out scenespec/results/label_rules_v0.json
"""
import argparse
import collections
import itertools
import json
import statistics
from pathlib import Path

from scenespec.analysis.hint_check import hint_extents_m
from scenespec.analysis.labeler import written
from scenespec.prompt import clean_hint

DATA, RESULTS = Path(__file__).parents[1] / "data", Path(__file__).parents[1] / "results"
AGREE = 0.50
SOURCES = ("teacher", "fewshot", "hint", "tuned")


def close(a, b):
    return all(max(x, y) / min(x, y) <= 1 + AGREE for x, y in zip(a, b))


def median_of(group):
    return [statistics.median(e[k] for e in group) for k in range(3)]


def three_of_four(estimates, need_teacher=False):
    usable = {s: e for s, e in estimates.items() if e}
    for size in range(len(usable), 2, -1):
        for group in itertools.combinations(usable, size):
            if (not need_teacher or "teacher" in group) and all(close(usable[a], usable[b]) for a, b in itertools.combinations(group, 2)):
                return median_of([usable[s] for s in group])
    return None


def teacher_plus_one(estimates):
    teacher = estimates.get("teacher")
    group = [e for s, e in estimates.items() if s != "teacher" and e and teacher and close(teacher, e)]
    return median_of([teacher, *group]) if group else None


RULES = {"three_of_four": three_of_four, "three_of_four_with_teacher": lambda e: three_of_four(e, True), "teacher_plus_one": teacher_plus_one,
         "teacher_alone": lambda e: e.get("teacher")}


def per_name(tasks, answers, read):
    by_name = collections.defaultdict(list)
    for task in tasks:
        by_name[task["object_name"]].append(task["id"])
    out = {}
    for name, ids in by_name.items():
        out[name] = {}
        for source in SOURCES:
            got = [e for e in (read[source](answers[source].get(i, {}).get("greedy")) for i in ids) if e]
            out[name][source] = median_of(got) if got else None
    return out


def measure(estimates, sizes):
    out = {}
    for rule, label in RULES.items():
        labels = {name: label(e) for name, e in estimates.items()}
        labeled = {n: v for n, v in labels.items() if v}
        outside = sorted(n for n, v in labeled.items() if not all(lo <= x <= hi for x, lo, hi in zip(v, sizes[n]["low"], sizes[n]["high"])))
        out[rule] = dict(names=len(labels), labeled=len(labeled), coverage_percent=round(100 * len(labeled) / len(labels), 1), inside=len(labeled) - len(outside),
                         inside_percent=round(100 * (len(labeled) - len(outside)) / len(labeled), 1) if labeled else None, names_outside=outside)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sizes = {**json.loads((DATA / "sizes_v3_reviewed.json").read_text())["objects"], **json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["objects"]}
    load = lambda *names: {k: v for name in names for k, v in json.loads((RESULTS / name).read_text())["outputs"].items()}      # noqa: E731
    lines = lambda name: [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]      # noqa: E731
    read = dict(teacher=written, fewshot=written, tuned=written, hint=lambda text: hint_extents_m(clean_hint(text)) if text else None)
    hints = load("gemma_base_hints_v1_all.json")
    train = per_name(lines("labeler_train_names_v0.jsonl"), dict(teacher=load("teacher_gpt-6.2-sol_train_v1_outputs.json", "teacher_gpt-6.2-sol_train_v3_new_outputs.json"),
                                                                  fewshot=load("hf/e_fewshot.json"), hint=hints, tuned=load("hf/e_v2.json")), read)
    unseen = per_name(lines("unseen_pooled_v0.jsonl"), dict(teacher=load("teacher_gpt-6.2-sol_dev_v0_outputs.json", "teacher_gpt-6.2-sol_dev2_v0_outputs.json"),
                                                             fewshot=load("gemma_base_fewshot_dev_v0_outputs.json", "gemma_base_fewshot_v0_dev2_v0_outputs.json"), hint=hints,
                                                             tuned=load("gemma_sft_v3_dev_v0_plus_dev2_samples5_outputs.json")), read)
    old = set(json.loads((DATA / "sft_v2_lookup.json").read_text())["objects"])
    out = dict(training_146_names=measure(train, sizes), training_107_new_names_tuned_never_saw=measure({n: e for n, e in train.items() if n not in old}, sizes),
               unseen_26_names=dict(note="per name, each source's estimate is its median over the name's tasks; tuned is v3, which never trained on these names", **measure(unseen, sizes)))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for part, rules in out.items():
        print("==", part)
        for rule, v in rules.items():
            if isinstance(v, dict):
                print(f"  {rule}: labeled {v['labeled']} of {v['names']} ({v['coverage_percent']}%), inside {v['inside']} ({v['inside_percent']}%), outside: {', '.join(v['names_outside'])}")


if __name__ == "__main__":
    main()
