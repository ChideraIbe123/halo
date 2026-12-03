"""Label tasks for the second name pool (v6): three swapped sentences per name that passed the sense question.

Each task's contract names the object as "<phrase> (<definition>)", so every source that sizes the object reads
the same sense; the sentence itself holds only the phrase. Sentences are taken from training sentences whose
target can hold any object the gripper can hold. Standard library only; calls nothing.

    python -m scenespec.tasks.build_label_tasks_v6 --out scenespec/data/label_tasks_v6.jsonl
"""
import argparse
import collections
import json
from pathlib import Path

from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.tasks.build_swaps import can_hold, order
from scenespec.tasks.parse import parse

DATA = Path(__file__).parents[1] / "data"
# The held-out check, second half: the same object as a held-out name under another word. My judgement after
# reading the 407 names that passed the sense question; listed in the report.
SAME_OBJECT = {"nicad": "a nickel-cadmium battery (dev2 battery)", "grissino": "a breadstick (test bread, stick)", "crescent roll": "a bread roll (test bread)", "zwieback": "twice-baked bread (test bread)",
               "gherkin": "a small cucumber (test cucumber)", "cocozelle": "a zucchini variety (dev2 zucchini)", "damson": "a plum (test plum)", "greengage": "a plum (test plum)",
               "plumcot": "a plum hybrid (test plum)", "autoinjector": "a self-injecting syringe (dev2 syringe)", "pencil box": "a pencil case (dev case)", "phonograph record": "a disc (test disc)",
               "tessera": "a small tile (test tile)", "tessella": "a small tile (test tile)", "edible corn": "an ear of corn (test cob)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default=str(DATA / "name_pool_v6.json"))
    ap.add_argument("--per_name", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    targets = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["targets"]
    widest = dict(low=[GRIPPER_MAX_WIDTH_M, GRIPPER_MAX_WIDTH_M, GRIPPER_MAX_WIDTH_M])
    donors = [d for d in (json.loads(line) for line in (DATA / "train_v1.jsonl").read_text().splitlines() if line.strip())
              if d["text"].count(d["contract"]["object"]) == 1 and can_hold(widest, targets[d["target_name"]], d["contract"]["relation"])]
    rows, short = [], {}
    names = [c for c in json.loads(Path(args.pool).read_text())["names"] if c["one_hand_object"] and c["name"] not in SAME_OBJECT]
    for c in names:
        by_slot = collections.defaultdict(list)
        for donor in sorted(donors, key=lambda d: order(c["name"] + d["id"])):
            text = donor["text"].replace(donor["contract"]["object"], c["phrase"])
            parsed = parse(text)
            if parsed.ok and parsed.object_phrase == c["phrase"] and parsed.target == donor["target_name"]:
                by_slot[(donor["target_name"], donor["contract"]["relation"])].append((text, donor, parsed))
        made = [by_slot[slot][0] for slot in sorted(by_slot, key=lambda slot: order(c["name"] + "|".join(slot)))[: args.per_name]]
        rows += [dict(id=f"label_v6_{c['name'].replace(' ', '_')}_{k:02d}", text=text, contract=dict(object=f"{c['phrase']} ({c['definition']})", target=parsed.target_phrase, relation=parsed.relation),
                      object_name=c["name"], target_name=parsed.target, synthetic=True, swapped_from=donor["id"], bucket="train", name_source=c["source"]) for k, (text, donor, parsed) in enumerate(made)]
        if len(made) < args.per_name:
            short[c["name"]] = len(made)
    Path(args.out).write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps(dict(names=len(names), dropped_same_object=len(SAME_OBJECT), tasks=len(rows), short=short, donors=len(donors), targets=len({r["target_name"] for r in rows}))))


if __name__ == "__main__":
    main()
