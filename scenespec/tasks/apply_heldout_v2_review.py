"""Apply the participant's hand review of 2026-12-04 to held-out set v2 (rules in DECISIONS.md, same date, evening).
No paid call, no GPU, nothing scored, no model answer. Reads the files the v2 builder wrote and rewrites the review
file's corr columns, the two task files, the split file, and writes the scorer's reference file for the two sets.

    python -m scenespec.tasks.apply_heldout_v2_review
"""
import collections
import csv
import json
import random
import statistics
from pathlib import Path

from scenespec.geometry import Contract, unsupported_reason
from scenespec.tasks.build_heldout_v2 import supported
from scenespec.tasks.build_swaps import can_hold

DATA = Path(__file__).parents[1] / "data"
RESULTS = Path(__file__).parents[1] / "results"
SEED = 20261204
DROPS = {
    "adult or hygiene item": "douche, dildo, vibrator, tampon, nipple, diaphragm",
    "the word in the sentence points to a different thing or to nothing clear": "bug, rule, movement, valve, rotor, bleu, maraschino, bartlett, bosc, gumbo, hammerhead, puff, queen, sole, solitaire, sprout, wasabi, crisp, "
                                                                                "clipper, dowel, slider, pimento, praline, nutmeg, sultana, catfish, eggshell",
    "vague word with no typical size": "amber, applicator, coupling, fastener, flatware, knickknack, glassware, wedge, buzzer, birdcall, linchpin, swivel, sinker, shim, marzipan, jerky, twig, gruyere",
    "too small, too thin, or usually a pile": "anchovy, macaroni, rivet, sashimi, sparkler, clove, raisin, cornhusk",
    "explosive": "firecracker",
}
OVERRIDES = """delight: 1.5 to 3, 2 to 3.5, 2 to 4
bottlecap: 0.5 to 2.2, 2.5 to 3.5, 2.5 to 3.5
carabiner: 0.4 to 1.2, 2.5 to 7.5, 5 to 12
fuse: 0.5 to 1, 0.5 to 2, 1.9 to 3.3
harmonica: 1.7 to 3.2, 2.4 to 4.5, 9.5 to 16
mozzarella: 3.5 to 7, 5 to 9, 6 to 13
prism: 1.5 to 5, 2 to 6, 2.5 to 15
aerosol: 3.5 to 7, 3.5 to 7, 10 to 25
badge: 0.2 to 1.2, 2.5 to 6, 2.5 to 9
buckle: 0.5 to 1.5, 2.5 to 6.5, 3.5 to 9
cheddar: 2.5 to 6, 4.5 to 10, 8 to 17
chisel: 1.5 to 3.5, 2 to 4, 15 to 30
cruller: 2 to 4.5, 3 to 10, 8 to 15
deodorant: 2.5 to 5.5, 4.5 to 7.5, 10 to 20
eyepiece: 2.3 to 5, 2.3 to 5, 4 to 10
knight: 1.8 to 4, 1.8 to 5, 3.5 to 8
pawn: 1.5 to 3.2, 1.5 to 3.2, 2.5 to 6
rook: 1.8 to 4, 1.8 to 4, 3 to 7
checker: 0.5 to 1.2, 2.4 to 4, 2.4 to 4
oreo: 0.8 to 1.5, 4.2 to 4.8, 4.2 to 4.8
walkie-talkie: 2.5 to 4.5, 4.5 to 7, 10 to 25
macadamia: 1 to 2.8, 1.3 to 2.8, 1.5 to 3
microprocessor: 0.3 to 1, 3.5 to 4.5, 3.5 to 4.6
saltine: 0.3 to 1, 4 to 5.6, 4 to 5.6
tweezers: 0.2 to 1, 0.6 to 1.5, 8 to 13
kiwi: 4 to 5.5, 4.5 to 6, 5 to 8
rasp: 1.5 to 3.5, 2.5 to 4.5, 20 to 36
usb: 0.5 to 1.5, 1.2 to 2.5, 3.5 to 8
smith: 6 to 8, 6.5 to 8.5, 6.5 to 9
beet: 4 to 8, 4.5 to 10, 5 to 11
cork: 1.8 to 2.6, 1.8 to 2.6, 3.5 to 5.4
plantain: 3.5 to 5.5, 4 to 9, 18 to 30"""
KEYS = ("smallest_cm", "middle_cm", "largest_cm")
BINS = ((0, 5, "under 5 cm"), (5, 10, "5 to 10 cm"), (10, 20, "10 to 20 cm"), (20, 1e9, "20 cm and over"))


def read_span(text):
    low, high = text.split(" to ")
    return [float(low), float(high)]


def say(span):
    return f"{span[0]:g} to {span[1]:g}"


def longest_side(mids_cm):
    """Counts of names by the midpoint of the reference range of the longest side."""
    return dict(names=len(mids_cm), median_cm=round(statistics.median(mids_cm), 1), **{label: sum(lo <= m < hi for m in mids_cm) for lo, hi, label in BINS})


def main():
    with open(DATA / "heldout_v2_review.csv", newline="") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames, list(reader)
    by_name = {r["name"]: r for r in rows}
    why = {name: group for group, names in DROPS.items() for name in names.split(", ")}
    overrides = {line.split(": ")[0]: [read_span(s) for s in line.split(": ")[1].split(", ")] for line in OVERRIDES.splitlines()}
    assert len(why) == 60 and set(why) <= set(by_name) and len(overrides) == 32 and set(overrides) <= set(by_name) - set(why)
    final, how, not_supported = {}, {}, []
    for r in rows:
        if r["name"] in why:
            continue
        ours = [read_span(r[f"openai_{k}"]) for k in KEYS]
        theirs = [read_span(r[f"xai_{k}"]) for k in KEYS] if r["xai_smallest_cm"] else None
        span = [[min(a[0], b[0]), max(a[1], b[1])] for a, b in zip(ours, theirs)] if theirs else ours
        note = "lower low end and higher high end of the OpenAI and xAI ranges" if theirs else "OpenAI range (no agreeing xAI range)"
        if r["name"] in overrides:
            span, note = overrides[r["name"]], "the participant's range, hand review 2026-12-04"
        if supported(span):
            final[r["name"]], how[r["name"]] = span, note
        else:
            not_supported.append(r["name"])
    sets = {key: sorted(n for n in final if by_name[n]["set"] == key) for key in "AB"}
    before, moved, neither = {k: len(v) for k, v in sets.items()}, [], []
    gap = len(sets["A"]) - len(sets["B"])
    big, small = ("A", "B") if gap > 0 else ("B", "A")
    if gap:
        picked = random.Random(SEED).sample(sets[big], (abs(gap) + 1) // 2)
        to_neither = picked[-1:] if abs(gap) % 2 else []          # an odd gap: the last pick goes to neither set
        moved, neither = [n for n in picked if n not in to_neither], to_neither
        sets[big] = [n for n in sets[big] if n not in picked]
        sets[small] = sorted(sets[small] + moved)
    where = {n: key for key in "AB" for n in sets[key]}
    # the scorer's reference file: object ranges in metres, the dev file's targets
    dev = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    objects = {n: dict(low=[round(v[0] / 100, 5) for v in final[n]], high=[round(v[1] / 100, 5) for v in final[n]], set=where[n], source=how[n]) for n in sorted(where)}
    sizes = dict(name="sizes_heldout_v2", units="metres", note="Held-out set v2 after the participant's hand review of 2026-12-04. Objects: scenespec/tasks/apply_heldout_v2_review.py. Targets: copied from "
                 "sizes_v3_names_reviewed.json. Never enters a training set.", task_overrides={}, provenance={}, objects=objects, targets=dev["targets"])
    old_tasks = {key: [json.loads(line) for line in (DATA / f"heldout_v2_set_{key.lower()}.jsonl").read_text().splitlines()] for key in "AB"}
    everything = {t["id"]: t for key in "AB" for t in old_tasks[key]}
    unsupported = collections.Counter()
    for key in "AB":
        tasks = []
        for t in sorted(everything.values(), key=lambda t: t["id"]):
            if where.get(t["object_name"]) != key:
                continue
            reason = unsupported_reason(Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"]), sizes)
            if reason is not None:
                unsupported[reason] += 1
            tasks.append(dict(t, set=key, fits_by_proposed_range=bool(can_hold(dict(low=objects[t["object_name"]]["low"]), dev["targets"][t["target_name"]], t["contract"]["relation"]))))
        assert len(tasks) == 3 * len(sets[key]), (key, len(tasks))
        (DATA / f"heldout_v2_set_{key.lower()}.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    assert not unsupported, unsupported
    (DATA / "sizes_heldout_v2.json").write_text(json.dumps(sizes, indent=1) + "\n")
    for r in rows:
        n = r["name"]
        if n in where:
            r["corr_keep"], r["corr_note"] = "yes", how[n] + (f"; moved from set {r['set']} to set {where[n]} (seed {SEED})" if where[n] != r["set"] else "")
            r["set"] = where[n]
            for k, span in zip(KEYS, final[n]):
                r[f"corr_{k}"] = say(span)
        else:
            r["corr_keep"] = "no"
            r["corr_note"] = why.get(n) or ("not supported by the final range" if n in not_supported else f"left out to keep the sets equal (seed {SEED})")
    with open(DATA / "heldout_v2_review.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    split = json.loads((DATA / "heldout_v2_split.json").read_text())
    split.update(set_a=sets["A"], set_b=sets["B"], rule="scenespec/tasks/build_heldout_v2.py finish, then scenespec/tasks/apply_heldout_v2_review.py",
                 hand_review=dict(date="2026-12-04", dropped={group: sorted(names.split(", ")) for group, names in DROPS.items()}, not_supported_by_final_range=not_supported, names_per_set_after_drops=before,
                                  moved_from_larger_to_smaller_set=moved, left_out_for_balance=neither, ranges=dict(collections.Counter(how[n].split(" (")[0] for n in where))))
    (DATA / "heldout_v2_split.json").write_text(json.dumps(split, indent=1) + "\n")
    # the longest side by set, next to the dev unseen names
    unseen = sorted({json.loads(line)["object_name"] for line in (DATA / "unseen_pooled_v0.jsonl").read_text().splitlines() if line.strip()})
    mid = lambda ref: 100 * (ref["low"][2] + ref["high"][2]) / 2      # noqa: E731
    table = {"set A": longest_side([mid(objects[n]) for n in sets["A"]]), "set B": longest_side([mid(objects[n]) for n in sets["B"]]),
             "dev unseen names": longest_side([mid(dev["objects"][n]) for n in unseen if dev["objects"].get(n, {}).get("low", [None] * 3)[2] is not None])}
    (RESULTS / "heldout_v2_longest_side.json").write_text(json.dumps(dict(note="Names by the midpoint of the reference range of the longest side. No model answer is involved.", table=table), indent=1) + "\n")
    print(json.dumps(dict(dropped_by_review=len(why), not_supported=not_supported, after_drops=before, moved=moved, left_out=neither, names={k: len(v) for k, v in sets.items()},
                          tasks={k: 3 * len(v) for k, v in sets.items()}, ranges=split["hand_review"]["ranges"], longest_side=table), indent=1))


if __name__ == "__main__":
    main()
