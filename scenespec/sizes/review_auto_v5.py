"""Apply the participant's hand review of the v5 auto-labels (2026-12-02) and the held-out check.

The participant went through all 191 auto-labels and 25 unlabeled names by hand: 95 labels stay, 25 names are
added with a label that needs the teacher in the agreeing group, 96 go. This script holds those lists as given,
recomputes the labels, runs the held-out check, and writes

- scenespec/data/sizes_auto_v5_review.csv   all 216 decisions with their reasons
- scenespec/data/sizes_auto_v5.json         only the kept names, with phrase and range

A range is the label plus or minus 25 percent, or plus or minus 3 mm where that is larger, clipped to the spec's
limits. The ranges filter training rows only; they are never a scoring reference.

    python -m scenespec.sizes.review_auto_v5
"""
import csv
import json
import statistics
from pathlib import Path

from scenespec.spec import SIZE_M
from scenespec.tasks.parse import parse

DATA = Path(__file__).parents[1] / "data"
AGREE, RANGE, FLOOR_M = 0.50, 0.25, 0.003

KEEP = """aerosol as aerosol can, anchovy, baba as rum baba, baklava as piece of baklava, ballpoint as ballpoint pen, balm as lip balm, bangle, beet, beetroot, bonbon, bratwurst, breathalyzer, briar as briar pipe, brioche as brioche bun, brooch, cellphone, chalk as piece of chalk, chili as chili pepper, chisel, chorizo, cigar, compact as makeup compact, cork, cranberry, crayfish, date, deodorant, domino, ducky as rubber ducky, enchilada, falafel, fig, fob as key fob, four as petit four, frank as frankfurter, fritter, gnocchi as piece of gnocchi, gooseberry, guava, harmonica, ice as ice cube, jalapeno, kaleidoscope, kazoo, kebab, kiev as chicken kiev, kiwi, knight as chess knight, leek, lolly as ice lolly, lure as fishing lure, macadamia as macadamia nut, macaroon, mackerel, mandarin, medal, monocle, morello as morello cherry, mussel, okra, olive, oreo, parsnip, pawn as chess pawn, pea, pepperoni as slice of pepperoni, pincer as pincers, pistachio, plantain, queen as chess queen, quince, rattle as baby rattle, rock, sardine, satsuma, scone, servo as servo motor, shaver as electric shaver, shortcake, sinker as fishing sinker, smith as granny smith apple, stamp as rubber stamp, stone, stripper as wire stripper, tamale, tangerine, ton as wonton, tortellini as piece of tortellini, truffle, turnip, tweezers, twinkie, usb as usb drive, walkie-talkie, whiting"""
# name [as phrase] and the participant's expected label in cm
ADD = """buckle as belt buckle 1.2 x 3.5 x 5
cashew 0.9 x 1.45 x 2.75
checker as checkers piece 0.8 x 3.2 x 3.2
chipotle as chipotle pepper 2.25 x 2.85 x 5.25
delight as piece of turkish delight 2.1 x 2.75 x 2.75
dumpling 3.25 x 4 x 6.5
level as torpedo level 2 x 4.5 x 23
locket 1 x 3 x 4
match as matchstick 0.5 x 0.5 x 4.75
mignon as filet mignon 3.75 x 5.5 x 6.75
nacho as nacho chip 0.7 x 5 x 6
nutmeg 1.8 x 1.9 x 2.5
pebble 1.9 x 2.85 x 4
peppermint as peppermint candy 0.7 x 2.5 x 2.5
pill 0.55 x 0.75 x 1.5
prism 3.5 x 4 x 6
raisin 0.85 x 0.95 x 1.2
ratchet as ratchet wrench 3 x 4.25 x 19
razor 2.35 x 4.1 x 13.75
retainer 1.8 x 4.5 x 6.5
rook as chess rook 3.5 x 3.5 x 4.25
scalpel 0.55 x 1.2 x 14.4
tack as thumbtack 1 x 1 x 1.3
taffy as piece of taffy 1.7 x 2.4 x 4.2
yo-yo 3.5 x 5.85 x 5.85"""
DROP = {
    "not one holdable object, or the word mostly means something else": "assistant, attachment, bling, bumper, circuit, clockwork, cramp, dainty, dial, dimmer, divinity, doughboy, eggshell, emblem, finder, flasher, foot, garnish, gouge, illumination, insert, jumble, lever, miniature, mount, nozzle, passkey, pedal, probe, prod, pull, reset, retractor, rib, scope, sheath, shunt, spike, stem, stump, upset",
    "two common senses with different sizes": "baton, beater, biscuit, handset, hotdog, transformer, wafer",
    "dish, class name or loose food with no fixed piece size": "berry, bleu, butterscotch, caramel, cheddar, citrus, gumbo, licorice, mousse, mozzarella, nougat, rind, sugarcane, tiramisu, venison, wasabi",
    "variety name that reads as another word": "anjou, bartlett, jonathan, pippin, windfall",
    "label does not match the real object": "bream, bugle, catfish, clove, crucible, dibble, dreidel, flare, fuse, huckleberry, laser, mousetrap, mulberry, pollack, ravioli, rhubarb, shooter, sultana, teeth",
    "same as or too close to a held-out name": "control, glassware, mic, soldier, spork",
    "not suitable for a public household set": "dildo, douche, vibrator",
}
# The held-out check, second half: the same object as a held-out name under another word. My judgement, listed in
# the report; the first half (a word of the phrase is a held-out name or its plural) and the standing compound
# rule of the v3 pool (the name ends in a held-out name) are applied by code below.
SAME_OBJECT = {"brioche": "a brioche bun is bread (test)", "pincer": "pincers are a kind of pliers (test)", "stripper": "a wire stripper is a pliers-type tool and often a wire cutter (test pliers, dev2 cutter)",
               "usb": "a usb drive is the same small usb device as a dongle (test)"}


def held_out_names():
    names = set()
    for file in ("dev_v0", "dev2_v0", "test_v0"):          # object names only; no test sentence or answer is read
        for line in (DATA / f"{file}.jsonl").read_text().splitlines():
            task = json.loads(line)
            if task["bucket"] == "eval_unseen_object":
                names.add(task["object_name"])
    return names


def sentence_phrase(phrase, name):
    """The wording that goes into task sentences: the phrase, or its part after "of" when the task parser cannot
    read the phrase ("piece of chalk" -> "chalk"), or the bare name ("checkers piece" -> "checker")."""
    for wording in (phrase, phrase.split(" of ")[-1], name):
        if parse(f"put the {wording} in the bowl").ok:
            return wording
    return None


def make_range(label):
    low = [max(SIZE_M[0], min(v * (1 - RANGE), v - FLOOR_M)) for v in label]
    high = [min(SIZE_M[1], max(v * (1 + RANGE), v + FLOOR_M)) for v in label]
    return [round(v, 5) for v in low], [round(v, 5) for v in high]


def teacher_label(estimates):
    """(label, sources): per-extent median of the teacher and every source that agrees with it within 50 percent on
    every sorted extent; None when the teacher is unreadable or no other source agrees."""
    teacher = estimates["teacher"]
    close = lambda a, b: all(max(x, y) / min(x, y) <= 1 + AGREE for x, y in zip(a, b))      # noqa: E731
    group = ["teacher"] + [s for s in ("fewshot", "hint", "tuned") if teacher and estimates[s] and close(teacher, estimates[s])]
    if not teacher or len(group) < 2:
        return None, group
    return [statistics.median(estimates[s][k] for s in group) for k in range(3)], group


def main():
    estimates = {r["name"]: r for r in json.loads((DATA / "sizes_auto_v5_estimates.json").read_text())}
    held, cm = held_out_names(), lambda e: "" if e is None else " x ".join(f"{v * 100:.4g}" for v in e)      # noqa: E731
    decisions = []
    for item in KEEP.split(", "):
        name, _, phrase = item.partition(" as ")
        decisions.append(dict(name=name, phrase=phrase or name, decision="keep", reason="hand check: label stays", label=estimates[name]["label"], rule="3 of 4 within 50 percent"))
    differ = []
    for line in ADD.splitlines():
        head, expected = line.rsplit(" ", 5)[0], [float(v) / 100 for v in line.split()[-5::2]]
        name, _, phrase = head.partition(" as ")
        label, group = teacher_label(estimates[name]["estimates"])
        if label is None or any(abs(a - b) > 0.002 for a, b in zip(label, expected)):
            differ.append(dict(name=name, mine_cm=cm(label), expected_cm=cm(expected), group=group))
        decisions.append(dict(name=name, phrase=phrase or name, decision="add", reason="hand check: added; teacher plus at least one agreeing source", label=label, rule="teacher and agreeing sources: " + "+".join(group)))
    for reason, names in DROP.items():
        decisions += [dict(name=name, phrase=estimates[name]["phrase"], decision="drop", reason=reason, label=estimates[name]["label"], rule="") for name in names.split(", ")]
    assert len(decisions) == 216 and len({d["name"] for d in decisions}) == 216, len(decisions)
    assert all(estimates[d["name"]]["label"] for d in decisions if d["decision"] != "add") and not any(estimates[d["name"]]["label"] for d in decisions if d["decision"] == "add")
    objects, dropped_held = {}, {}
    for d in decisions:
        d["sentence_phrase"] = ""
        if d["decision"] == "drop":
            continue
        words = d["phrase"].replace("-", " ").split() + [d["name"]]
        hit = sorted({h for h in held for w in words if w in (h, h + "s", h + "es")})
        compound = sorted({h for h in held for w in (d["phrase"].split()[-1], d["name"]) if w != h and w.endswith((h, h + "s", h + "es"))})
        why = (f"held-out check: the phrase holds the held-out name {hit[0]}" if hit else f"held-out check: compound of the held-out name {compound[0]}" if compound
               else f"held-out check: {SAME_OBJECT[d['name']]}" if d["name"] in SAME_OBJECT else "")
        if why:
            dropped_held[d["name"]] = why
            d["decision"], d["reason"] = "drop_held_out", f"{d['reason']}; then {why}"
            continue
        d["sentence_phrase"] = sentence_phrase(d["phrase"], d["name"])
        low, high = make_range(d["label"])
        objects[d["name"]] = dict(rule="supported", low=low, high=high, label=[round(v, 5) for v in d["label"]], phrase=d["phrase"], sentence_phrase=d["sentence_phrase"], confidence="auto", headline=False,
                                  evidence="auto_label", label_rule=d["rule"], review="participant hand check of the auto-label, 2026-12-02")
    with open(DATA / "sizes_auto_v5_review.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "phrase", "sentence_phrase", "decision", "reason", "label_rule", "teacher_cm", "fewshot_cm", "hint_cm", "v3u_cm", "label_cm", "range_low_cm", "range_high_cm"])
        for d in sorted(decisions, key=lambda d: d["name"]):
            e, kept = estimates[d["name"]]["estimates"], objects.get(d["name"])
            writer.writerow([d["name"], d["phrase"], d["sentence_phrase"], d["decision"], d["reason"], d["rule"], *[cm(e[s]) for s in ("teacher", "fewshot", "hint", "tuned")], cm(d["label"]),
                             cm(kept and kept["low"]), cm(kept and kept["high"])])
    (DATA / "sizes_auto_v5.json").write_text(json.dumps(dict(
        name="sizes_auto_v5", units="metres",
        rule="label: 3 of 4 estimates within 50 percent (95 hand-kept names) or the teacher plus every source agreeing with it within 50 percent (25 hand-added names), per-extent median; "
             "range: label plus or minus 25 percent, or plus or minus 3 mm where larger, clipped to 5 mm and 30 cm",
        provenance="Auto-labeled from model estimates, then every name checked by hand by the participant (2026-12-02). For filtering training rows only. NOT a reference for scoring dev, dev2 or test.",
        objects=objects), indent=1) + "\n")
    print(json.dumps(dict(decisions=len(decisions), kept=len(objects), dropped_by_held_out_check=dropped_held, added_labels_differing_over_2mm=differ,
                          sentence_phrase_differs={n: [o["phrase"], o["sentence_phrase"]] for n, o in objects.items() if o["phrase"] != o["sentence_phrase"]},
                          held_out_names=len(held)), indent=1))


if __name__ == "__main__":
    main()
