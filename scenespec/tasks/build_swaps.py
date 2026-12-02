"""Tasks for new object names: real DROID sentences first, then sentences made by swapping the name into real
training sentences, marked synthetic. Standard library only; calls nothing.

A swap is made only into a training sentence whose target can hold the new object by the reference sizes: for
"in", the object's smallest possible footprint (it may stand on end) fits inside the target's largest inner
half-width with the checker's clearance; for "on", its narrow side rests on the target's largest half-width.

    python -m scenespec.tasks.build_swaps --sizes <reference with the new names> --names <names.json> --per_name 10 --out scenespec/data/train_v3_new_names.jsonl
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

from scenespec.geometry import FIT_CLEARANCE_M, GRIPPER_MAX_WIDTH_M
from scenespec.spec import TARGET_HALF_M
from scenespec.tasks.parse import parse

DATA = Path(__file__).parents[1] / "data"


def can_hold(object_ref, target_ref, relation):
    """True when some object inside its range fits some target inside its range, for the spec's limits."""
    half = min(target_ref["half_m"][1], TARGET_HALF_M[1])
    smallest, middle, _ = object_ref["low"]
    if middle > GRIPPER_MAX_WIDTH_M:
        return False
    if relation == "in":
        return math.hypot(smallest, middle) / 2 <= half - FIT_CLEARANCE_M
    return smallest / 2 <= half


def order(key):
    return hashlib.sha256(f"swaps_v3:{key}".encode()).hexdigest()


def tasks_for(name, sizes, real, donors, per_name, prefix):
    """Up to `per_name` tasks for one name: its real sentences, then swaps spread over targets and relations."""
    out, seen = [], set()
    for text in sorted(real, key=order):
        parsed = parse(text)
        if len(out) < per_name and parsed.ok and parsed.target in sizes["targets"] and text not in seen:
            seen.add(text)
            out.append(dict(text=text, contract=dict(object=parsed.object_phrase, target=parsed.target_phrase, relation=parsed.relation), object_name=name, target_name=parsed.target, synthetic=False))
    by_slot = collections.defaultdict(list)
    for donor in sorted(donors, key=lambda d: order(name + d["id"])):
        phrase = donor["contract"]["object"]
        if donor["text"].count(phrase) != 1 or not can_hold(sizes["objects"][name], sizes["targets"][donor["target_name"]], donor["contract"]["relation"]):
            continue
        # the reviewed phrase ("coffee capsule") and the bare name are both offered; the picker below takes the phrase
        # in two of every three swaps. A phrase the parser cannot read (one with "of") falls back to the name.
        options = []
        for wording in (sizes["objects"][name].get("phrase") or name, name):
            text = donor["text"].replace(phrase, wording)
            parsed = parse(text)
            if parsed.ok and parsed.object == name and parsed.target == donor["target_name"]:
                options.append((text, donor, parsed))
        if options:
            by_slot[(donor["target_name"], donor["contract"]["relation"])].append(options)
    slots, swaps = sorted(by_slot, key=lambda slot: order(name + "|".join(slot))), 0
    while len(out) < per_name and any(by_slot[s] for s in slots):
        for slot in slots:          # one sentence per target and relation in turn, for variety
            if len(out) < per_name and by_slot[slot]:
                options = by_slot[slot].pop(0)
                text, donor, parsed = options[0] if swaps % 3 != 2 else options[-1]          # every third swap uses the bare name
                if text in seen:
                    continue
                swaps += 1
                seen.add(text)
                out.append(dict(text=text, contract=dict(object=parsed.object_phrase, target=parsed.target_phrase, relation=parsed.relation), object_name=name, target_name=parsed.target,
                                synthetic=True, swapped_from=donor["id"]))
    return [dict(id=f"{prefix}_{name}_{k:02d}", **task) for k, task in enumerate(out)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--names", required=True, help="JSON list of object names to make tasks for")
    ap.add_argument("--per_name", type=int, default=10)
    ap.add_argument("--bucket", default="train")
    ap.add_argument("--prefix", default="train_v3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sizes, names = json.loads(Path(args.sizes).read_text()), json.loads(Path(args.names).read_text())
    donors = [json.loads(line) for line in (DATA / "train_v1.jsonl").read_text().splitlines() if line.strip()]
    real = collections.defaultdict(list)
    for line in (DATA / "droid_tasks_v0.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["bucket"] == "train":
            real[row["object"]].append(row["text"])
    rows, short = [], {}
    for name in names:
        made = tasks_for(name, sizes, real[name], donors, args.per_name, args.prefix)
        ref = sizes["objects"][name]
        rows += [dict(task, bucket=args.bucket, evidence=ref.get("evidence", ""), confidence=ref.get("confidence", ""), name_list=ref.get("review", "")) for task in made]
        if len(made) < args.per_name:
            short[name] = len(made)
    Path(args.out).write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps(dict(names=len(names), tasks=len(rows), real=sum(not r["synthetic"] for r in rows), synthetic=sum(r["synthetic"] for r in rows), names_short_of_target=short,
                          targets=len({r["target_name"] for r in rows}))))


if __name__ == "__main__":
    main()
