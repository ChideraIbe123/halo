"""Build the task lists of two extra views of the frozen test set, from text and names only. No model answer is read.

  no_name_only_twin   test tasks with no training sentence that equals theirs once the object phrase is blanked
                      (and no exact twin): the tasks a near-duplicate check would not flag.
  by_training_rows    test tasks bucketed by how many training rows their object name has: 0, 1 to 20, 21 to 100,
                      over 100.

Training set: sft_v3u, the official model's. The views were defined and logged before the test set was scored.

    python -m scenespec.analysis.test_views --out scenespec/data/test_views_v0.json
"""
import argparse
import collections
import json
from pathlib import Path

from scenespec.analysis.overlap_audit import DATA, blank, clean

BINS = (("0", 0, 0), ("1 to 20", 1, 20), ("21 to 100", 21, 100), ("over 100", 101, 10 ** 9))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in (DATA / "sft_v3u_verified.jsonl").read_text().splitlines() if line.strip()]
    train = list({r["id"]: r for r in rows}.values())
    exact, blanks, per_name = {clean(t["text"]) for t in train}, {blank(t) for t in train} - {None}, collections.Counter(r["object_name"] for r in rows)
    test = [json.loads(line) for line in (DATA / "test_v0.jsonl").read_text().splitlines() if line.strip()]
    no_twin = [t["id"] for t in test if clean(t["text"]) not in exact and blank(t) not in blanks]
    by_rows = {label: [t["id"] for t in test if low <= per_name.get(t["object_name"], 0) <= high] for label, low, high in BINS}
    bucket = {t["id"]: t["bucket"] for t in test}
    count = lambda ids: dict(tasks=len(ids), **collections.Counter(bucket[i] for i in ids))      # noqa: E731
    out = dict(name="test_views_v0", note="Task lists only, built from task text and object names. Defined before the test set was scored.", training_set="sft_v3u",
               counts=dict(test_tasks=len(test), no_name_only_twin=count(no_twin), by_training_rows={k: count(v) for k, v in by_rows.items()}),
               no_name_only_twin=no_twin, by_training_rows=by_rows)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"], indent=1))


if __name__ == "__main__":
    main()
