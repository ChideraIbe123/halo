"""Report-only reading of saved dev results on unseen object names: passes per name and method, which check each
method fails by name, and the copied-size rate. Reads saved files only.

Copied-size rate: the share of unseen-object answers whose three object sizes (sorted) are exactly the most common
size of one training object name. A looser count is given beside it: exactly the size of any training row.

    python -m scenespec.analysis.unseen_objects --tasks scenespec/data/dev_v0.jsonl --out scenespec/results/dev_v0_unseen_objects.json
"""
import argparse
import collections
import json
from pathlib import Path

RESULTS = "scenespec/results/dev_v0_strict3_{}_greedy.json"
METHODS = {"tuned_v2": "gemma_sft_v2", "tuned_v1": "gemma_sft_v1", "fewshot_earlier": "gemma_fewshot_v0", "fewshot_strict": "gemma_fewshot_v1", "teacher": "sol", "base": "gemma_base"}
TRAINED_ON = {"tuned_v1": "scenespec/data/sft_v1_verified.jsonl"}      # every other method is compared with the v2 training rows
V2_ROWS = "scenespec/data/sft_v2_verified.jsonl"


def failed_checks(row):
    """The reasons one failed answer gives, in the report's words."""
    if row["reason"].startswith("stage1:"):
        return ["out of bounds" if row["reason"] == "stage1:out_of_bounds" else "not valid JSON"]
    names = {"object_size_plausible": "object size", "target_size_plausible": "target size", "object_fits_target": "does not fit", "not_in_goal_at_start": "overlap at start",
             "graspable_width": "too wide to grasp", "kind_matches_relation": "wrong target kind"}
    return [names.get(k, k) for k, ok in row["checks"].items() if ok is not True]


def common_sizes(path):
    """{sorted size triple: training name} for the most common size of each training object name."""
    by = collections.defaultdict(collections.Counter)
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        by[row["object_name"]][tuple(round(v, 6) for v in sorted(row["spec"]["object"]["size_m"]))] += 1
    every = {}
    for name, counts in by.items():
        for size, n in counts.items():
            if n > every.get(size, ("", 0))[1]:
                every[size] = (name, n)
    return {counts.most_common(1)[0][0]: name for name, counts in by.items()}, {size: name for size, (name, n) in every.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tasks = {json.loads(line)["id"]: json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()}
    passes, failures, copied = collections.defaultdict(dict), {}, {}
    for label, file in METHODS.items():
        rows = [r for r in json.loads(Path(RESULTS.format(file)).read_text())["results"] if r["unsupported"] is None and r["group"] == "unseen_object"]
        common, every = common_sizes(TRAINED_ON.get(label, V2_ROWS))
        by_name, hits, sources, any_hits, any_sources = collections.defaultdict(collections.Counter), 0, collections.Counter(), 0, collections.Counter()
        for r in rows:
            name = tasks[r["id"]]["object_name"]
            passes[name].setdefault("tasks", 0)
            passes[name][label] = passes[name].get(label, 0) + (r["passed"] is True)
            if label == "tuned_v2":
                passes[name]["tasks"] += 1
            if not r["passed"]:
                by_name[name].update(failed_checks(r))
            sizes = r["against_reference"] and tuple(round(v, 6) for v in r["against_reference"]["object_sorted_m"])
            if sizes in common:
                hits += 1
                sources[f"{name} <- {common[sizes]}"] += 1
            if sizes in every:          # looser: the size of any training row, credited to the name that uses it most
                any_hits += 1
                any_sources[f"{name} <- {every[sizes]}"] += 1
        failures[label] = {name: dict(c) for name, c in by_name.items()}
        copied[label] = dict(answers=len(rows), copied=hits, percent=round(100 * hits / len(rows), 1), compared_with=TRAINED_ON.get(label, V2_ROWS), pairs=dict(sources.most_common()),
                             any_training_row=dict(copied=any_hits, percent=round(100 * any_hits / len(rows), 1), pairs=dict(any_sources.most_common())))
    out = dict(passes=dict(passes), totals={label: sum(v.get(label, 0) for v in passes.values()) for label in METHODS}, failed_checks=failures, copied_size=copied)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["totals"]))
    for name, v in sorted(passes.items(), key=lambda kv: -kv[1]["tasks"]):
        print(name, v["tasks"], "|", *[v.get(label, 0) for label in METHODS])
    for label in ("fewshot_earlier", "fewshot_strict", "tuned_v2"):
        print(label, json.dumps(failures[label]))
    for label, c in copied.items():
        print(label, c["copied"], "of", c["answers"], c["percent"], c["pairs"], "| any row:", c["any_training_row"]["copied"], c["any_training_row"]["percent"], c["any_training_row"]["pairs"])


if __name__ == "__main__":
    main()
