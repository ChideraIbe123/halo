"""Freeze the held-out test set: tasks from the unseen-object, unseen-pair and seen-object eval buckets.

The file is written once and never used for prompt tuning, teacher selection or reference fixes. The pilot and
the training sample are excluded. One task per group (same object phrase, relation and target phrase).

    python -m scenespec.tasks.build_test_set --tasks scenespec/data/droid_tasks_v0.jsonl --exclude scenespec/data/pilot_v0.jsonl scenespec/data/train_sample_v0.jsonl --out scenespec/data/test_v0.jsonl
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

TEST_NAME = "test_v0"
QUOTA = {"eval_unseen_object": 130, "eval_unseen_pair": 90, "eval_seen": 80}
MAX_PER_OBJECT = {"eval_unseen_object": 12, "eval_unseen_pair": 12, "eval_seen": 6}     # no one object name dominates a bucket


def rank(key):
    return hashlib.sha256(f"{TEST_NAME}:{key}".encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f"{args.out} exists: the test set is frozen and is not rebuilt")
    used = {json.loads(line)["text"] for file in args.exclude for line in Path(file).read_text().splitlines() if line.strip()}
    with open(args.tasks) as f:
        rows = [json.loads(line) for line in f]
    picked = []
    for bucket, quota in QUOTA.items():
        per_object, groups, taken = collections.Counter(), set(), 0
        for row in sorted((r for r in rows if r["bucket"] == bucket and r["text"] not in used), key=lambda r: rank(r["text"])):
            group = (row["object_phrase"], row["relation"], row["target_phrase"])
            if taken < quota and group not in groups and per_object[row["object"]] < MAX_PER_OBJECT[bucket]:
                groups.add(group)
                per_object[row["object"]] += 1
                picked.append(row)
                taken += 1
    with open(args.out, "w") as f:
        for k, row in enumerate(picked):
            f.write(json.dumps(dict(id=f"{TEST_NAME}_{k:04d}", text=row["text"], contract=dict(object=row["object_phrase"], target=row["target_phrase"], relation=row["relation"]),
                                    object_name=row["object"], target_name=row["target"], bucket=row["bucket"])) + "\n")
    count = collections.Counter(r["bucket"] for r in picked)
    print(json.dumps(dict(tasks=len(picked), by_bucket=dict(count), object_names={b: len({r["object"] for r in picked if r["bucket"] == b}) for b in count},
                          relations=dict(collections.Counter(r["relation"] for r in picked)))))


if __name__ == "__main__":
    main()
