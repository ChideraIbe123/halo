"""Pick the development set: supported tasks from the eval buckets that are not in the frozen test set.

Used for measuring methods and tuning prompts. Never trained on: its labels come from eval buckets, and the
training-set builder also refuses any label listed here.

    python -m scenespec.tasks.build_dev_set --tasks scenespec/data/tasks_v1.jsonl --out scenespec/data/dev_v0.jsonl
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

DEV_NAME = "dev_v0"
QUOTA = {"eval_unseen_object": 100, "eval_unseen_pair": 60, "eval_seen": 40}
MAX_PER_OBJECT = 10


def rank(key):
    return hashlib.sha256(f"{DEV_NAME}:{key}".encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="tasks_v1.jsonl from scenespec.tasks.apply_references")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} exists: the dev set is fixed and is not rebuilt")
    with open(args.tasks) as f:
        rows = [json.loads(line) for line in f]
    picked = []
    for bucket, quota in QUOTA.items():
        per_object, groups, taken = collections.Counter(), set(), 0
        pool = sorted((r for r in rows if r["bucket"] == bucket and r["status"] == "supported" and not r["in_test"]), key=lambda r: rank(r["text"]))
        for row in pool:
            group = (row["object_phrase"], row["relation"], row["target_phrase"])
            if taken < quota and group not in groups and per_object[row["object"]] < MAX_PER_OBJECT:
                groups.add(group)
                per_object[row["object"]] += 1
                picked.append(row)
                taken += 1
    with open(args.out, "w") as f:
        for k, row in enumerate(picked):
            f.write(json.dumps(dict(id=f"{DEV_NAME}_{k:04d}", text=row["text"], contract=dict(object=row["object_phrase"], target=row["target_phrase"], relation=row["relation"]),
                                    object_name=row["object"], target_name=row["target"], bucket=row["bucket"], headline=row["headline"])) + "\n")
    count = collections.Counter(r["bucket"] for r in picked)
    print(json.dumps(dict(tasks=len(picked), by_bucket=dict(count), headline={b: sum(r["headline"] for r in picked if r["bucket"] == b) for b in count},
                          object_names={b: len({r["object"] for r in picked if r["bucket"] == b}) for b in count})))


if __name__ == "__main__":
    main()
