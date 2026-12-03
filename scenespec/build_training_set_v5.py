"""Build training set v5: every v3u row, plus the verified rows of the hand-checked auto-labeled names with at
most CAP rows per new name. A new row passed stages 1 to 3 with the auto range as its size reference; whether it
also passed stage 4 is recorded on the row. No held-out object name of dev, dev2 or test may have a row.

    python -m scenespec.build_training_set_v5 --old scenespec/data/sft_v3u_verified.jsonl --new scenespec/data/sft_v5_new_verified.jsonl --new_tasks scenespec/data/train_v5_new.jsonl --out scenespec/data/sft_v5
"""
import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path

from scenespec.build_training_set_v3 import CAP, capped
from scenespec.prompt import build_prompt
from scenespec.sizes.review_auto_v5 import held_out_names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("old", "new", "new_tasks", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--cap", type=int, default=CAP)
    args = ap.parse_args()
    load = lambda path: [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]      # noqa: E731
    old, tasks = load(args.old), {t["id"]: t for t in load(args.new_tasks)}
    by_name = collections.defaultdict(list)
    for row in load(args.new):
        task = tasks[row["id"]]
        by_name[row["object_name"]].append(dict(row, new_name=True, synthetic=task["synthetic"], evidence=task["evidence"], confidence=task["confidence"], name_list=task["name_list"],
                                                checked_stages="1-4" if row["stage4"] is True else "1-3"))
    new = [row for name in sorted(by_name) for row in capped(by_name[name], args.cap)]
    final = old + new
    leaked = sorted({r["object_name"] for r in final} & held_out_names())
    clash = sorted({r["object_name"] for r in old} & set(by_name))
    if leaked or clash:
        raise SystemExit(f"held-out names with rows: {leaked}; new names that are old names: {clash}")
    stem = Path(args.out)
    with open(f"{stem}.jsonl", "w") as f:
        for row in final:
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["text"], row["contract"])}, {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
    with open(f"{stem}_verified.jsonl", "w") as f:
        for row in final:
            f.write(json.dumps(row) + "\n")
    names = sorted({t["object_name"] for t in tasks.values()})
    per_name = {n: len(capped(by_name[n], args.cap)) if n in by_name else 0 for n in names}
    counts = sorted(per_name.values())
    count = lambda key: dict(collections.Counter(str(r[key]) for r in new).most_common())      # noqa: E731
    summary = dict(rows=len(final), old_rows=len(old), new_rows=len(new), new_rows_before_cap=sum(map(len, by_name.values())), cap=args.cap, new_names=len(names), new_names_with_rows=len(by_name),
                   rows_per_new_name=dict(lowest=counts[0], middle=statistics.median(counts), highest=counts[-1]), new_names_under_5_rows={n: c for n, c in per_name.items() if c < 5},
                   new_rows_by_proposer=count("proposer"), new_rows_by_checked_stages=count("checked_stages"), new_tasks_with_rows=len({r["id"] for r in new}), new_tasks=len(tasks),
                   object_names=len({r["object_name"] for r in final}), per_new_name=per_name, sha256=hashlib.sha256(Path(f"{stem}.jsonl").read_bytes()).hexdigest())
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_new_name"}, indent=1))


if __name__ == "__main__":
    main()
