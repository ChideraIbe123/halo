"""Break down size-plausibility failures in a scored result file: by bucket, by object or target, by dimension,
and by how far outside the reference range the written value is. Reads saved results only.

    python -m scenespec.analysis.size_failures --results scenespec/results/dev_v0_gemma_sft_v1_thinkoff_greedy.json --sizes scenespec/data/sizes_v1_reviewed.json --tasks scenespec/data/dev_v0.jsonl
"""
import argparse
import collections
import json
from pathlib import Path

from scenespec.geometry import SIZE_TOLERANCE

OBJECT_DIMENSIONS = ("smallest", "middle", "largest")
BANDS = ((0.10, "within 10% of the allowed limit"), (0.30, "10 to 30% past it"), (1.00, "30 to 100% past it"), (float("inf"), "more than 100% past it"))


def misses(value, low, high):
    """(direction, how far past the allowed limit as a fraction of that limit), or None when the value is allowed."""
    floor, ceiling = low * (1 - SIZE_TOLERANCE), high * (1 + SIZE_TOLERANCE)
    if value < floor:
        return "too small", (floor - value) / floor
    if value > ceiling:
        return "too large", (value - ceiling) / ceiling
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    sizes = json.loads(Path(args.sizes).read_text())
    names = {json.loads(line)["id"]: json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()}
    by_bucket, by_side, by_dimension, by_band = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    by_name, examples, tasks_failed = collections.Counter(), collections.defaultdict(list), 0
    for row in json.loads(Path(args.results).read_text())["results"]:
        if row["unsupported"] is not None or row["passed"] or "size" not in row.get("causes", []):
            continue
        tasks_failed += 1
        by_bucket[row["group"]] += 1
        task, spec = names[row["id"]], json.loads(row["output"])
        found = []
        ref = sizes["objects"][task["object_name"]]
        for label, value, low, high in zip(OBJECT_DIMENSIONS, sorted(spec["object"]["size_m"]), ref["low"], ref["high"]):
            miss = misses(value, low, high)
            if miss:
                found.append(("object", task["object_name"], label, value, low, high, *miss))
        ref = sizes["targets"][task["target_name"]]
        for label, value, (low, high) in (("half-width", spec["target"]["half_m"], ref["half_m"]), ("height", spec["target"]["height_m"], ref["height_m"])):
            miss = misses(value, low, high)
            if miss:
                found.append(("target", task["target_name"], label, value, low, high, *miss))
        for side in {f[0] for f in found}:
            by_side[side] += 1
        for side, name, label, value, low, high, direction, far in found:
            by_dimension[f"{side} {label} {direction}"] += 1
            by_band[next(text for limit, text in BANDS if far <= limit)] += 1
            by_name[f"{name} ({side})"] += 1
            examples[f"{name} ({side})"].append(f"{label} {value:g} m, range {low:g} to {high:g} ({direction}, {far:.0%} past the limit) [{row['id'][-4:]}]")
    report = dict(results=args.results, tasks_failing_on_size=tasks_failed, by_bucket=dict(by_bucket), tasks_by_side=dict(by_side), dimensions=dict(by_dimension.most_common()),
                  how_far=dict(by_band), top_names=[dict(name=n, failures=c, examples=examples[n][:4]) for n, c in by_name.most_common(args.top)])
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
