"""Build training set v3: the v2 rows plus the verified rows of the new object names, with at most about CAP rows
per object name and every row labelled with the evidence level of its object's size reference.

- A new name with fewer than MIN_ROWS verified rows is dropped and listed in the summary.
- Where a name has more than CAP rows, rows are taken in turn across its (target, relation) groups and, inside a
  group, across its tasks, so the cap keeps the variety of tasks and targets.
- A held-out name of the second dev set must have no row; the build stops if one does.

    python -m scenespec.build_training_set_v3 --old scenespec/data/sft_v2_verified.jsonl --new scenespec/data/sft_v3_new_verified.jsonl \
        --new_tasks scenespec/data/train_v3_new.jsonl --sizes scenespec/data/sizes_v3_names_reviewed.json --split scenespec/data/names_v3_split.json --out scenespec/data/sft_v3
"""
import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path

from scenespec.geometry import STAGE4_UNSUPPORTED_OBJECTS
from scenespec.prompt import build_prompt

CAP, MIN_ROWS = 60, 8


def order(key):
    return hashlib.sha256(f"sft_v3:{key}".encode()).hexdigest()


def capped(rows, cap=None):
    """At most CAP rows of one object name: one row per (target, relation) group in turn, and inside a group one row
    per task in turn."""
    cap = CAP if cap is None else cap
    if len(rows) <= cap:
        return rows
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in sorted(rows, key=lambda r: order(json.dumps(r, sort_keys=True))):
        groups[(row["target_name"], row["contract"]["relation"])][row["id"]].append(row)
    queues = {}
    for group, by_task in groups.items():          # a group's queue: first row of each task, then second rows, ...
        tasks = sorted(by_task, key=order)
        queues[group] = [by_task[t][k] for k in range(max(map(len, by_task.values()))) for t in tasks if k < len(by_task[t])]
    out, names = [], sorted(queues, key=lambda g: order("|".join(g)))
    while len(out) < cap:
        for group in names:
            if queues[group] and len(out) < cap:
                out.append(queues[group].pop(0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("old", "new", "new_tasks", "sizes", "split", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--never_train", nargs="*", default=[])
    ap.add_argument("--cap", type=int, default=CAP, help="most rows per object name")
    ap.add_argument("--cap_new_only", action="store_true", help="apply the cap to the new names only and keep every row of the old names")
    args = ap.parse_args()
    load = lambda path: [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]      # noqa: E731
    sizes, split = json.loads(Path(args.sizes).read_text())["objects"], json.loads(Path(args.split).read_text())
    new_tasks = {t["id"]: t for t in load(args.new_tasks)}
    forbidden = {row["text"] for file in args.never_train for row in load(file)}
    rows = []
    for row in load(args.old):
        rows.append(dict(row, new_name=False, synthetic=False, evidence=sizes[row["object_name"]].get("evidence", "main_review"), confidence=sizes[row["object_name"]]["confidence"]))
    for row in load(args.new):
        task = new_tasks[row["id"]]
        rows.append(dict(row, new_name=True, synthetic=task["synthetic"], evidence=task["evidence"], confidence=task["confidence"], name_list=task["name_list"],
                         checked_stages="1-3" if row["object_name"] in STAGE4_UNSUPPORTED_OBJECTS else "1-4"))
    leaked = sorted({r["object_name"] for r in rows} & set(split["held_out"])) + sorted({r["text"] for r in rows} & forbidden)
    if leaked:
        raise SystemExit(f"held-out names or never-train sentences have training rows: {leaked[:5]}")
    by_name = collections.defaultdict(list)
    for row in rows:
        by_name[row["object_name"]].append(row)
    dropped = {name: len(v) for name, v in by_name.items() if v[0]["new_name"] and len(v) < MIN_ROWS}
    no_rows = sorted(set(split["training"]) - set(by_name))
    kept = {name: (v if args.cap_new_only and not v[0]["new_name"] else capped(v, args.cap)) for name, v in by_name.items() if name not in dropped}
    final = [row for name in sorted(kept) for row in kept[name]]
    stem = Path(args.out)
    with open(f"{stem}.jsonl", "w") as f:
        for row in final:
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["text"], row["contract"])}, {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
    with open(f"{stem}_verified.jsonl", "w") as f:
        for row in final:
            f.write(json.dumps(row) + "\n")
    objects, targets = collections.defaultdict(list), collections.defaultdict(list)
    for row in final:
        objects[row["object_name"]].append(sorted(row["spec"]["object"]["size_m"]))
        targets[row["target_name"]].append((row["spec"]["target"]["half_m"], row["spec"]["target"]["height_m"]))
    median = lambda values: [round(statistics.median(column), 4) for column in zip(*values)]      # noqa: E731
    Path(f"{stem}_lookup.json").write_text(json.dumps(dict(name=f"{stem.name}_lookup", note="Per name, the median of the verified training specs. Object extents are sorted ascending.",
                                                           objects={n: dict(size=median(v), specs=len(v)) for n, v in sorted(objects.items())},
                                                           targets={n: dict(half_m=median(v)[0], height_m=median(v)[1], specs=len(v)) for n, v in sorted(targets.items())}), indent=1) + "\n")
    count = lambda key: dict(collections.Counter(str(r[key]) for r in final).most_common())      # noqa: E731
    summary = dict(rows=len(final), rows_before_cap=sum(len(v) for n, v in by_name.items() if n not in dropped), cap=args.cap, cap_new_only=args.cap_new_only, min_rows_for_a_new_name=MIN_ROWS,
                   object_names=len(kept), old_names=sum(not v[0]["new_name"] for v in kept.values()), new_names=sum(v[0]["new_name"] for v in kept.values()),
                   new_names_dropped_for_few_rows=dropped, new_names_with_no_verified_row=no_rows, names_cut_by_cap={n: len(by_name[n]) for n in kept if len(by_name[n]) > len(kept[n])},
                   rows_per_new_name={n: len(v) for n, v in sorted(kept.items()) if v[0]["new_name"]}, rows_per_old_name={n: len(v) for n, v in sorted(kept.items()) if not v[0]["new_name"]},
                   rows_by_proposer=count("proposer"), rows_by_evidence=count("evidence"), rows_by_confidence=count("confidence"), synthetic_rows=sum(r["synthetic"] for r in final),
                   rows_by_checked_stages=count("checked_stages"), tasks=len({r["id"] for r in final}), targets=len(targets),
                   sha256=hashlib.sha256(Path(f"{stem}.jsonl").read_bytes()).hexdigest())
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows_per_new_name", "rows_per_old_name")}, indent=1))


if __name__ == "__main__":
    main()
