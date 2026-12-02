"""Report-only reading of saved dev results on unseen object names: passes per name and method, which check each
method fails by name. Reads saved files only. Written sizes per name are in scenespec/analysis/written_sizes.py.

    python -m scenespec.analysis.unseen_objects --tasks scenespec/data/dev_v0.jsonl --out scenespec/results/dev_v0_unseen_objects.json
"""
import argparse
import collections
import json
from pathlib import Path

RESULTS = "scenespec/results/dev_v0_strict3_{}_greedy.json"
METHODS = {"tuned_v2": "gemma_sft_v2", "tuned_v1": "gemma_sft_v1", "fewshot_earlier": "gemma_fewshot_v0", "fewshot_strict": "gemma_fewshot_v1", "teacher": "sol", "base": "gemma_base"}


def failed_checks(row):
    """The reasons one failed answer gives, in the report's words."""
    if row["reason"].startswith("stage1:"):
        return ["out of bounds" if row["reason"] == "stage1:out_of_bounds" else "not valid JSON"]
    names = {"object_size_plausible": "object size", "target_size_plausible": "target size", "object_fits_target": "does not fit", "not_in_goal_at_start": "overlap at start",
             "graspable_width": "too wide to grasp", "kind_matches_relation": "wrong target kind"}
    return [names.get(k, k) for k, ok in row["checks"].items() if ok is not True]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tasks = {json.loads(line)["id"]: json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()}
    passes, failures = collections.defaultdict(dict), {}
    for label, file in METHODS.items():
        rows = [r for r in json.loads(Path(RESULTS.format(file)).read_text())["results"] if r["unsupported"] is None and r["group"] == "unseen_object"]
        by_name = collections.defaultdict(collections.Counter)
        for r in rows:
            name = tasks[r["id"]]["object_name"]
            passes[name].setdefault("tasks", 0)
            passes[name][label] = passes[name].get(label, 0) + (r["passed"] is True)
            if label == "tuned_v2":
                passes[name]["tasks"] += 1
            if not r["passed"]:
                by_name[name].update(failed_checks(r))
        failures[label] = {name: dict(c) for name, c in by_name.items()}
    out = dict(passes=dict(passes), totals={label: sum(v.get(label, 0) for v in passes.values()) for label in METHODS}, failed_checks=failures)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["totals"]))
    for name, v in sorted(passes.items(), key=lambda kv: -kv[1]["tasks"]):
        print(name, v["tasks"], "|", *[v.get(label, 0) for label in METHODS])
    for label in ("fewshot_earlier", "fewshot_strict", "tuned_v2"):
        print(label, json.dumps(failures[label]))


if __name__ == "__main__":
    main()
