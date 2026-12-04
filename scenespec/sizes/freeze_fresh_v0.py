"""Freeze the fresh set after the participant's review of all 40 names (2026-12-03, night): 23 names stay with the
ranges below, 17 go. Nothing is scored here and no model is run.

Writes
- scenespec/data/fresh_v0_review.csv            the corr_ columns filled for the 23 kept names, a note for the 17
- scenespec/data/sizes_fresh_v0_reviewed.json   object ranges for the 23 names; targets copied from the dev references
- scenespec/data/fresh_v0.jsonl                 69 tasks; each sentence the parser could not read is rewritten by
                                                hand (same object, target and relation) and checked with the parser
- scenespec/data/fresh_v0_names.json            kept and dropped names (the dropped names stay out of training too)

The scorer is not changed. The ranges, notes and drop reasons are the participant's, as given.

    python -m scenespec.sizes.freeze_fresh_v0
"""
import csv
import json
from pathlib import Path

from scenespec.tasks.parse import parse

DATA = Path(__file__).parents[1] / "data"
# name: low cm, high cm (sorted extents), note
RANGES = {
    "acerola": ([1, 1, 1], [3.5, 3.5, 3.5], "Three pages give 1 to 3 cm across."),
    "bail": ([0.8, 0.8, 9], [2.2, 2.2, 12], "The Laws give 10.95 and 11.1 cm long. Thickness by my judgment."),
    "cannoli": ([2, 2, 7], [5, 5.5, 20], "One page gives 9 to 20 cm long. Width by my judgment."),
    "crankbait": ([0.8, 1.4, 4], [2.5, 3.5, 9.5], "Pages give 4.9 by 1.1 by 1.7 and 7.5 long."),
    "creaser": ([0.5, 1.3, 12], [1.5, 3.5, 18], "Pages give 17 by 3.2, 14.5 by 1.5 and 14 by 1.9."),
    "dauber": ([1.4, 1.4, 9], [4.5, 4.5, 18], "Pages give 12.7 by 1.7, 12.4 by 4.4 and 10 to 13 tall. Polish daubers run longer."),
    "earbud": ([1.2, 1.5, 1.7], [2.3, 2.6, 4.5], "One page gives 4.05 by 1.65 by 1.8, one gives 1.7 for a bud with no stem."),
    "jaboticaba": ([1.5, 1.5, 1.5], [4, 4, 4.2], "Pages give 2.5 and up to 4 across."),
    "jujube": ([1, 1, 1.5], [3, 3.2, 5], "Pages give 1.5 to 4 long and 1 to 2 wide. Large kinds are bigger."),
    "keycap": ([0.7, 1.5, 1.6], [1.5, 2, 3.8], "Pages give 1.8 wide and 0.94 to 1.19 tall. 3.8 allows a two-unit key."),
    "loofah": ([5, 5, 9], [10.5, 10.5, 30], "Pages give 20 by 7, 45 by 9 and 11.4 across. Cut pieces are shorter."),
    "magnifier": ([0.8, 4.5, 11], [3, 10.5, 26], "One page gives 21.6 by 7.6 by 2.5. Small hand lenses are shorter."),
    "mangosteen": ([3.5, 4, 4], [7.5, 8, 8], "Pages give 4 to 7 and 6 to 8 across."),
    "mirabelle": ([1.8, 1.8, 1.8], [3.6, 3.6, 3.8], "Pages give 2.2, 3 and 2 to 3 across."),
    "organizer": ([1, 1.5, 7], [3, 5.5, 11], "Pages give 8.5 by 2.6 by 2 and 8.3 by 5.1 by 1.6. The wall-mounted page is a different thing."),
    "pushpin": ([0.5, 0.5, 1], [1.3, 1.7, 2.8], "Pages give 2 by 1.6 by 0.9, 1 by 0.5 and a 0.95 head."),
    "pyx": ([1.2, 4, 4], [3.5, 7.5, 7.5], "Pages give 5.1 by 1.9, 5.3 by 1.8 and 5.1 by 1.6."),
    "sclerometer": ([1.3, 2, 6.5], [3, 6.2, 19], "Pages give 16.5 by 2.4 by 1.6 and 7.6 by 5.4 by 2.6."),
    "stickbait": ([1, 1.2, 8], [3.5, 4.5, 20], "Pages give 14 and 18 long. Freshwater ones are shorter."),
    "swab": ([0.5, 0.5, 7], [1.3, 1.5, 17], "Pages give 8 to 16 long."),
    "thumbtack": ([0.5, 0.7, 0.8], [1.2, 1.3, 1.5], "Pages give a 0.9 head and 0.8 to 0.95 long."),
    "tomatillo": ([2, 2.3, 2.3], [6, 6.5, 6.5], "Pages give 2.5 to 5 across."),
    "triomino": ([0.5, 3.5, 4], [1, 4.8, 5.5], "One page gives 5.1 cm sides, which makes the tile 4.4 tall."),
}
DROPPED = {
    "no usable page": "bap beignet caramel cotter doornail mandrel teeth pretzel",
    "outside the task limits": "icicle lorgnette retriever taro s-hook",
    "mixes different things": "knucklebone tuber",
    "too close to a test name": "pincer",
    "dropped in the v5 review": "retractor",
}
# Sentences the task parser could not read, rewritten by hand: same object, target and relation.
REWRITE = {
    "could you place the acerola inside the other container?": "move the acerola into the other container",
    "please place the cricket bail in the black cup.": "set the cricket bail inside the black cup",
    "would you place the cannoli in the blue container?": "move the cannoli into the blue container",
    "could you place the seam creaser inside the bottle crate?": "drop the seam creaser into the bottle crate",
    "please set the dauber inside the tupperware container.": "set the dauber inside the tupperware container",
    "please place the jaboticaba in the orange plate.": "grab the jaboticaba and drop it into the orange plate",
    "the jujube is to be placed inside the blue box.": "take the jujube, then place it inside the blue box",
    "please place the loofah on the blue bowl.": "lay the loofah on the blue bowl",
    "please place the mangosteen inside the silver pot.": "lift the mangosteen and set it inside the silver pot",
    "the mirabelle should be placed on top of the purple cup.": "get the mirabelle, then set it on top of the purple cup",
    "please place the pushpin in the plastic pan.": "drop the pushpin into the plastic pan",
    "the pyx should be placed inside the white basket.": "move the pyx into the white basket",
    "the sclerometer should be placed on top of the purple cup.": "position the sclerometer on top of the purple cup",
    "could you lay the swab on the wooden box?": "lay the swab on the wooden box",
    "would you set the tomatillo on the green block?": "set the tomatillo onto the green block",
    "please set the triomino on top of the clear container.": "position the triomino on top of the clear container",
}
GRIPPER_MAX_WIDTH_M = 0.08


def main():
    why = {name: reason for reason, names in DROPPED.items() for name in names.split()}
    assert len(RANGES) == 23 and len(why) == 17 and not set(RANGES) & set(why)
    names_file = json.loads((DATA / "fresh_v0_names.json").read_text())
    assert set(names_file["names"]) == set(RANGES) | set(why), set(names_file["names"]) ^ (set(RANGES) | set(why))
    # review CSV
    path = DATA / "fresh_v0_review.csv"
    rows = list(csv.DictReader(path.open()))
    fields = list(rows[0])
    for r in rows:
        if r["name"] in RANGES:
            low, high, note = RANGES[r["name"]]
            for k, col in enumerate(("corr_smallest_cm", "corr_middle_cm", "corr_largest_cm")):
                r[col] = f"{low[k]:g} to {high[k]:g}"
            r["corr_gripper_rule"], r["corr_note"] = "supported", note
        else:
            r["corr_note"] = f"DROPPED: {why[r['name']]}"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    # references
    dev = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    objects = {}
    for name, (low, high, note) in RANGES.items():
        assert all(0.5 <= a <= b <= 30 for a, b in zip(low, high)) and low == sorted(low) and high == sorted(high), name
        assert low[1] / 100 <= GRIPPER_MAX_WIDTH_M, name          # every kept object can be gripped across its middle extent
        objects[name] = dict(rule="supported", low=[round(v / 100, 5) for v in low], high=[round(v / 100, 5) for v in high], confidence="reviewed", headline=True,
                             phrase=names_file["phrases"][name], note=note, review="participant review of the evidence pages, 2026-12-03")
    (DATA / "sizes_fresh_v0_reviewed.json").write_text(json.dumps(dict(
        name="sizes_fresh_v0_reviewed", units="metres", task_overrides={},
        provenance="Object ranges set by the participant on 2026-12-03 from the evidence pages in fresh_v0_evidence.json and, where a note says so, by judgment. "
                   "Targets are copied unchanged from sizes_v3_names_reviewed.json. For the fresh set only; scored once, at the end.",
        objects=objects, targets=dev["targets"]), indent=1) + "\n")
    # tasks
    tasks, rewritten = [], 0
    for line in (DATA / "fresh_v0.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t["object_name"] not in RANGES:
            continue
        if t["text"] in REWRITE:
            t["rewritten_by_claude_from"], t["text"], rewritten = t["text"], REWRITE[t["text"]], rewritten + 1
        p = parse(t["text"])
        assert p.ok and p.object == t["object_name"] and p.target == t["target_name"] and p.relation == t["contract"]["relation"], (t["text"], p)
        assert p.object_phrase == t["contract"]["object"] and p.target_phrase == t["contract"]["target"], (t["text"], p)
        assert t["target_name"] in dev["targets"], t["target_name"]
        if "parser_reads_it" in t:
            t["parser_reads_it"] = True
        tasks.append(t)
    assert len(tasks) == 69 and len({t["text"] for t in tasks}) == 69, len(tasks)
    (DATA / "fresh_v0.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    names_file.update(kept=sorted(RANGES), dropped=why, dropped_note="Dropped in the participant's review of 2026-12-03. Dropped names stay out of training too.")
    (DATA / "fresh_v0_names.json").write_text(json.dumps(names_file, indent=1) + "\n")
    print(json.dumps(dict(kept_names=len(RANGES), dropped_names=len(why), tasks=len(tasks), rewritten=rewritten, relations={r: sum(t["contract"]["relation"] == r for t in tasks) for r in ("in", "on")}), indent=1))


if __name__ == "__main__":
    main()
