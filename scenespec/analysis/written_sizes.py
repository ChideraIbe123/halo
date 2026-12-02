"""Report-only: for each unseen object name, the sizes a method wrote next to the nearest training name's sizes and
the reference range. This replaces the copied-size rate, which did not capture the problem. Reads saved files only.

The nearest training name is the one whose median training size is closest to the written size (root of the summed
squared log ratios of the three sorted extents).

    python -m scenespec.analysis.written_sizes --results scenespec/results/dev_v0_strict3_gemma_sft_v2_greedy.json --rows scenespec/data/sft_v2_verified.jsonl \\
        --tasks scenespec/data/dev_v0.jsonl --out scenespec/results/dev_v0_written_sizes_sft_v2.json
"""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("results", "rows", "tasks", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--group", default="unseen_object")
    args = ap.parse_args()
    tasks = {json.loads(line)["id"]: json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()}
    trained = collections.defaultdict(list)
    for line in Path(args.rows).read_text().splitlines():
        row = json.loads(line)
        trained[row["object_name"]].append(sorted(row["spec"]["object"]["size_m"]))
    medians = {name: [statistics.median(size[k] for size in sizes) for k in range(3)] for name, sizes in trained.items()}
    written = collections.defaultdict(list)
    for r in json.loads(Path(args.results).read_text())["results"]:
        if r["unsupported"] is None and r["group"] == args.group and r["against_reference"]:
            written[tasks[r["id"]]["object_name"]].append((tuple(r["against_reference"]["object_sorted_m"]), r["against_reference"], r["checks"].get("object_size_plausible")))
    out = {}
    for name, answers in sorted(written.items(), key=lambda kv: -len(kv[1])):
        size, count = collections.Counter(a[0] for a in answers).most_common(1)[0]
        distance, nearest = min((math.sqrt(sum(math.log(a / b) ** 2 for a, b in zip(size, median))), other) for other, median in medians.items())
        reference = answers[0][1]
        out[name] = dict(answers=len(answers), object_size_ok=sum(a[2] is True for a in answers), most_common_written_m=list(size), written_that_way=count,
                         nearest_training_name=nearest, nearest_training_median_m=[round(v, 4) for v in medians[nearest]], log_distance=round(distance, 3),
                         in_training=name in medians, reference_low_m=reference["object_reference_low"], reference_high_m=reference["object_reference_high"],
                         outside=[("smallest", "middle", "largest")[k] for k in range(3) if not reference["object_reference_low"][k] <= size[k] <= reference["object_reference_high"][k]])
    Path(args.out).write_text(json.dumps(dict(results=args.results, training_rows=args.rows, names=out), indent=1) + "\n")
    for name, v in out.items():
        print(f"{name} | {v['object_size_ok']}/{v['answers']} | {v['most_common_written_m']} x{v['written_that_way']} | {v['nearest_training_name']} {v['nearest_training_median_m']} | "
              f"{v['reference_low_m']} to {v['reference_high_m']} | outside: {', '.join(v['outside']) or 'none'}")


if __name__ == "__main__":
    main()
