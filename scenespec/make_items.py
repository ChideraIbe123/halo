"""Fresh eval items of the same kind as the eval set, from a seed. No network, no model, CPU only, seconds to run.

    python -m scenespec.make_items --n 1000 --seed 20261206 --out items.jsonl --sizes_out items_sizes.json
    python -m scenespec.eval --data items.jsonl --sizes items_sizes.json --seed 0 --bootstrap_mujoco [--adapter <Hub ID or folder> --self_splice --donor_vote]

    python -m scenespec.make_items --sentence "put the stapler in the box" --out one.jsonl --sizes_out one_sizes.json      # one hand-written task

Object names come from the size table (scenespec/data/size_table_v1.json). By default only names that a common
object list holds (LVIS, THINGS, Open Images, Objects365, DROID task labels) are used, not names from WordNet
alone (--any_list lifts that). Two buckets, half each by default (--unseen_share): `eval_unseen_object`, names that
are not in the training list by the eval command's own test, and `eval_seen`, training names. Every item passes
the scorer's supported test with its size range (reviewed files first, the size table second), some object in
range fits its target, and the task parser reads the sentence back. Sentences come from a small grammar; by
default none equals a training sentence, even with the object name swapped (--allow_training_sentences lifts that).
The same seed gives the same items; a new seed gives items nobody has seen.
"""
import argparse
import json
import random
from pathlib import Path

from scenespec.geometry import Contract, unsupported_reason
from scenespec.size_lookup import DATA, load_chain
from scenespec.tasks.build_swaps import can_hold
from scenespec.tasks.parse import head_noun, parse

TABLE = DATA / "size_table_v1.json"
TRAIN_NAMES = DATA / "train_names_v3u.json"
SPLIT = DATA / "names_v12_split.json"          # the unseen bucket draws only its held-out names (scenespec/tasks/build_split_v12.py)
TEMPLATES = DATA / "train_templates_v11.json"          # training sentences with the object phrase masked (scenespec/analysis/contamination.py --templates_out)
CONTAINERS = ("bowl", "cup", "mug", "box", "pot", "container", "basket", "bin", "crate", "jar", "bucket", "lunchbox", "pan")
SURFACES = ("plate", "tray", "mat", "board", "pan", "box", "book")
PLACE = ("put", "place", "move", "drop", "set", "transfer", "lay", "position", "keep")
PICK = ("pick up", "take", "grab", "lift", "get")
JOIN = (" and", " and then", ", then", " then")
FROM = ("", "", " from the table", " from the counter", " from the desk")
RELATION = dict(**{"in": ("in", "into", "inside", "inside of")}, on=("on", "onto", "on top of"))
COLOURS = ("red", "blue", "green", "yellow", "white", "black", "grey", "pink", "purple", "brown")
TARGET_WORDS = COLOURS + ("metal", "plastic", "wooden", "small", "large")
OBJECT_COLOUR_SHARE, TARGET_WORD_SHARE, PICK_FORM_SHARE = 0.25, 0.5, 0.5


def masked(text, phrase):
    """The sentence in lower case with the object phrase replaced by a placeholder, as the contamination report masks it."""
    from scenespec.analysis.contamination import mask      # noqa: PLC0415 - standard library only; kept out of the import of the eval

    return mask(text, phrase)


def sentence(rng, phrase, target_phrase, relation):
    word = rng.choice(RELATION[relation])
    if rng.random() < PICK_FORM_SHARE:
        return f"{rng.choice(PICK)} the {phrase}{rng.choice(FROM)}{rng.choice(JOIN)} {rng.choice(PLACE)} it {word} the {target_phrase}"
    return f"{rng.choice(PLACE)} the {phrase} {word} the {target_phrase}"


def task_row(text, object_name, target_name, bucket):
    read = parse(text)
    return dict(text=text, contract=dict(object=read.object_phrase, target=read.target_phrase, relation=read.relation), object_name=object_name, target_name=target_name,
                bucket=bucket, synthetic=True, target_kind="container" if read.relation == "in" else "surface")


def pools(objects, targets, any_list=False, split=SPLIT):
    """(unseen names, seen names) the generator can draw from: in the table, supported by the scorer with their range,
    readable by the parser, and with at least one target that some object in range fits. With `split`, an unseen name
    must also be a held-out name of that file, so no name a later adapter trained on can be drawn."""
    table = json.loads(TABLE.read_text())["names"]
    trained = set(json.loads(TRAIN_NAMES.read_text())["names"])
    held = set(json.loads(Path(split).read_text())["held_out"]) if split and Path(split).exists() else None
    slots = [(t, "in") for t in CONTAINERS] + [(t, "on") for t in SURFACES]
    unseen, seen = {}, {}
    for name, entry in sorted(table.items()):
        if not parse(f"put the {name} in the box").ok and not parse(f"put the {name} on the plate").ok:
            continue
        fits = [(t, r) for t, r in slots if t != head_noun(name) and unsupported_reason(Contract(name, t, r, name, t), dict(objects=objects, targets=targets)) is None and can_hold(objects[name], targets[t], r)]
        if not fits:
            continue
        if name in trained:
            seen[name] = fits
        elif head_noun(name) not in trained and (any_list or entry["lists"]) and (held is None or name in held):
            unseen[name] = fits
    return unseen, seen


def generate(n, seed, unseen_share=0.5, any_list=False, allow_training_sentences=False):
    objects, targets = load_chain()
    unseen, seen = pools(objects, targets, any_list)
    templates = set() if allow_training_sentences else set(json.loads(TEMPLATES.read_text())["object_masked"])
    rng, items, texts = random.Random(seed), [], set()
    for bucket, pool, count in (("eval_unseen_object", unseen, round(n * unseen_share)), ("eval_seen", seen, n - round(n * unseen_share))):
        names, made = [], 0
        while made < count:
            if not names:          # every name once, in a shuffled order, before any name comes again
                names = sorted(pool)
                rng.shuffle(names)
            name = names.pop()
            for _ in range(50):
                target, relation = rng.choice(pool[name])
                phrase = f"{rng.choice(COLOURS)} {name}" if rng.random() < OBJECT_COLOUR_SHARE else name
                target_phrase = f"{rng.choice(TARGET_WORDS)} {target}" if rng.random() < TARGET_WORD_SHARE else target
                text = sentence(rng, phrase, target_phrase, relation)
                read = parse(text)
                if read.ok and read.object_phrase == phrase and read.target == target and read.relation == relation and text not in texts and masked(text, phrase) not in templates:
                    texts.add(text)
                    items.append(dict(id=f"gen_{seed}_{len(items):05d}", **task_row(text, name, target, bucket), generator=dict(seed=seed)))
                    made += 1
                    break
    sizes = dict(name=f"sizes for make_items seed {seed}", note="Reviewed ranges where a reviewed file holds the name; otherwise the size table's range, agreed by two model labs and not hand reviewed.",
                 objects={t["object_name"]: objects[t["object_name"]] for t in items}, targets={t["target_name"]: targets[t["target_name"]] for t in items})
    return items, sizes, dict(unseen_names_available=len(unseen), seen_names_available=len(seen))


def one_sentence(text):
    """(task row, sizes, message) for a hand-written sentence. The object name is the object phrase when a range is on
    file for it, else its head noun; a task with no range is written all the same and the eval counts it as unsupported."""
    objects, targets = load_chain()
    read = parse(text)
    if not read.ok:
        raise SystemExit(f"the task parser cannot read this sentence ({read.reason}). Forms it reads: 'put the <object> in|on the <target>' and 'pick up the <object> and put it in|on the <target>'.")
    name = read.object_phrase if read.object_phrase in objects else read.object
    trained = set(json.loads(TRAIN_NAMES.read_text())["names"])
    row = dict(id="hand_0000", **task_row(text, name, read.target, "eval_seen" if name in trained else "eval_unseen_object"))
    sizes = dict(name="sizes for one hand-written task", objects={k: objects[k] for k in (name,) if k in objects}, targets={k: targets[k] for k in (read.target,) if k in targets})
    reason = unsupported_reason(Contract(object_name=name, target_name=read.target, **row["contract"]), sizes)
    message = "supported" if reason is None else f"unsupported ({reason}): object name '{name}', target '{read.target}'. Targets with a range on file: {', '.join(sorted(targets))}"
    return row, sizes, message


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="task file to write (JSONL)")
    ap.add_argument("--sizes_out", help="size ranges of the written tasks; the eval finds the same ranges by itself when this is left out")
    ap.add_argument("--sentence", help="write one task row for this hand-written sentence instead of generating")
    ap.add_argument("--unseen_share", type=float, default=0.5, help="share of items whose object name is not in the training list")
    ap.add_argument("--any_list", action="store_true", help="also use table names that only WordNet or our own pools hold")
    ap.add_argument("--allow_training_sentences", action="store_true", help="do not reject a sentence that equals a training sentence with the object name swapped")
    args = ap.parse_args()
    if args.sentence:
        row, sizes, message = one_sentence(args.sentence)
        items, report = [row], dict(sentence=args.sentence, object_name=row["object_name"], target_name=row["target_name"], bucket=row["bucket"], status=message)
    else:
        items, sizes, available = generate(args.n, args.seed, args.unseen_share, args.any_list, args.allow_training_sentences)
        report = dict(items=len(items), seed=args.seed, by_bucket={b: sum(t["bucket"] == b for t in items) for b in ("eval_unseen_object", "eval_seen")},
                      distinct_object_names={b: len({t["object_name"] for t in items if t["bucket"] == b}) for b in ("eval_unseen_object", "eval_seen")}, **available)
    Path(args.out).write_text("".join(json.dumps(t) + "\n" for t in items))
    if args.sizes_out:
        Path(args.sizes_out).write_text(json.dumps(sizes, indent=1) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
