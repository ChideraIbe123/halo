"""Pick the pilot tasks: a small fixed sample of the task table, one per object name, with its contract.

    python -m scenespec.tasks.build_pilot --tasks scenespec/data/droid_tasks_v0.jsonl --out scenespec/data/pilot_v0.jsonl
"""
import argparse
import hashlib
import json

PILOT_NAME = "pilot_v0"
# labels per bucket; the unseen buckets are the headline, so they get more than their share of the table
QUOTA = {"eval_unseen_object": 8, "eval_unseen_pair": 4, "eval_seen": 4, "train": 4}
MIN_OBJECT_LABELS = 10      # a pilot object should be one the dataset really talks about


def rank(key):
    return hashlib.sha256(f"{PILOT_NAME}:{key}".encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.tasks) as f:
        rows = [json.loads(line) for line in f]
    labels_per_object = {}
    for row in rows:
        labels_per_object[row["object"]] = labels_per_object.get(row["object"], 0) + 1
    picked, used_objects = [], set()
    for bucket, quota in QUOTA.items():
        pool = sorted((r for r in rows if r["bucket"] == bucket and labels_per_object[r["object"]] >= MIN_OBJECT_LABELS), key=lambda r: rank(r["text"]))
        taken = 0
        for row in pool:
            if taken < quota and row["object"] not in used_objects:
                used_objects.add(row["object"])
                picked.append(row)
                taken += 1
        if taken < quota:
            raise SystemExit(f"bucket {bucket} has only {taken} usable objects, {quota} wanted")
    with open(args.out, "w") as f:
        for k, row in enumerate(picked):
            f.write(json.dumps(dict(id=f"{PILOT_NAME}_{k:02d}", text=row["text"], contract=dict(object=row["object_phrase"], target=row["target_phrase"], relation=row["relation"]),
                                    object_name=row["object"], target_name=row["target"], bucket=row["bucket"], hand_checked=False)) + "\n")
    print(f"wrote {len(picked)} tasks to {args.out}")


if __name__ == "__main__":
    main()
