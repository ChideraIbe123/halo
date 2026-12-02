"""Pick training tasks to send to the teacher: labels from the train bucket whose object and target both have a
hand-reviewed size reference, spread evenly over object names.

    python -m scenespec.tasks.build_train_sample --tasks scenespec/data/droid_tasks_v0.jsonl --sizes scenespec/data/sizes_pilot_v0.json --count 200 --out scenespec/data/train_sample_v0.jsonl
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from scenespec.geometry import Contract, unsupported_reason

SAMPLE_NAME = "train_sample_v0"


def rank(key):
    return hashlib.sha256(f"{SAMPLE_NAME}:{key}".encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sizes = json.loads(Path(args.sizes).read_text())
    by_object = collections.defaultdict(list)
    with open(args.tasks) as f:
        for line in f:
            row = json.loads(line)
            contract = Contract(object=row["object_phrase"], target=row["target_phrase"], relation=row["relation"], object_name=row["object"], target_name=row["target"])
            if row["bucket"] == "train" and unsupported_reason(contract, sizes) is None:
                by_object[row["object"]].append(row)
    queues = {name: sorted(rows, key=lambda r: rank(r["text"])) for name, rows in sorted(by_object.items())}
    picked = []
    while len(picked) < args.count and any(queues.values()):
        for name in queues:                      # one label per object name per round
            if queues[name] and len(picked) < args.count:
                picked.append(queues[name].pop(0))
    with open(args.out, "w") as f:
        for k, row in enumerate(picked):
            f.write(json.dumps(dict(id=f"{SAMPLE_NAME}_{k:04d}", text=row["text"], contract=dict(object=row["object_phrase"], target=row["target_phrase"], relation=row["relation"]),
                                    object_name=row["object"], target_name=row["target"], bucket=row["bucket"])) + "\n")
    print(json.dumps(dict(tasks=len(picked), eligible={n: len(r) for n, r in by_object.items()}, per_object=dict(collections.Counter(r["object"] for r in picked)),
                          per_target=dict(collections.Counter(r["target"] for r in picked)))))


if __name__ == "__main__":
    main()
