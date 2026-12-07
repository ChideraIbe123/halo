"""Test set v1: generated multi-object items. No network, no model.

300 items by default: half with training names only (names with a scene row in the official training set) and half
that include one held-out name from the generator's unseen pool (never in any training row), each half split evenly
over clutter tasks and two object tasks. In the held-out half the held-out name is one of the objects to move in
every two object task and in every other clutter task (in the other clutter tasks it is clutter). No sentence equals
a v1 training sentence.

With --new_templates (the second test set, the one that counts) every sentence also uses a template that no training
row uses: other lead-ins, place verbs, pick verbs and joins, checked against the training rows' templates.

    python -m scenespec.multi.make_items --n 300 --seed 20261209 --out scenespec/multi/data/test_multi_v1.jsonl --sizes_out scenespec/multi/data/test_multi_v1_sizes.json
"""
import argparse
import json
import math
import random
from pathlib import Path

from scenespec.geometry import FIT_CLEARANCE_M, GRIPPER_MAX_WIDTH_M, Contract, unsupported_reason
from scenespec.make_items import CONTAINERS, SURFACES, TARGET_WORDS, pools
from scenespec.multi.contamination import template
from scenespec.multi.geometry import CENTRE_MARGIN_M, PLACE_GAP_M
from scenespec.multi.sentences import clutter_sentence, parse_v1, two_sentence
from scenespec.size_lookup import load_chain
from scenespec.spec import TARGET_HALF_M
from scenespec.tasks.build_swaps import can_hold
from scenespec.tasks.parse import head_noun, parse

DATA, OUT = Path(__file__).parents[1] / "data", Path(__file__).parent / "data"
SLOTS = [(t, "in") for t in CONTAINERS] + [(t, "on") for t in SURFACES]


def training_pool(objects, targets):
    """{name: [(target, relation)]} for names with a scene row in the official training set, as make_items.pools builds its pools."""
    out = {}
    for name in sorted(json.loads((DATA / "train_names_v12.json").read_text())["names"]):
        if name not in objects or " and " in name or not (parse(f"put the {name} in the box").ok or parse(f"put the {name} on the plate").ok):
            continue
        fits = [(t, r) for t, r in SLOTS if t != head_noun(name) and unsupported_reason(Contract(name, t, r, name, t), dict(objects=objects, targets=targets)) is None and can_hold(objects[name], targets[t], r)]
        if fits:
            out[name] = fits
    return out


def two_can_share(a, b, target, relation):
    """True when the smallest objects in the two ranges fit the largest target in range together, side by side."""
    half = min(target["half_m"][1], TARGET_HALF_M[1])
    if max(a["low"][1], b["low"][1]) > GRIPPER_MAX_WIDTH_M:
        return False
    if relation == "in":
        return (math.hypot(a["low"][0], a["low"][1]) + math.hypot(b["low"][0], b["low"][1])) / 2 + PLACE_GAP_M / 2 <= half - FIT_CLEARANCE_M
    return (a["low"][0] + b["low"][0]) / 2 + PLACE_GAP_M / 2 + CENTRE_MARGIN_M <= half


def generate(n, seed, new_templates=False):
    objects, targets = load_chain()
    unseen, _ = pools(objects, targets)
    train = training_pool(objects, targets)
    known = {json.loads(line)["text"] for line in (OUT / "sft_multi_v1_verified.jsonl").read_text().splitlines() if line.strip()} if (OUT / "sft_multi_v1_verified.jsonl").exists() else set()
    rows = [json.loads(line) for line in (OUT / "sft_multi_v1_verified.jsonl").read_text().splitlines() if line.strip()] if new_templates else []
    templates = {template(r) for r in rows}
    rng, items, texts = random.Random(seed), [], set()
    for bucket in ("training_names", "held_out_name"):
        for kind in ("clutter", "two"):
            made = 0
            while made < n // 4:
                held = rng.choice(sorted(unseen)) if bucket == "held_out_name" else None
                held_moves = kind == "two" or made % 2 == 0
                count = 2 if kind == "two" else rng.choice((2, 3, 4))
                names = rng.sample(sorted(train), count - (1 if held else 0))
                if kind == "two":
                    task = [held, names[0]] if held else names[:2]
                    rng.shuffle(task)
                    listed = list(task)
                else:
                    task = [held] if held and held_moves else [names[0]]
                    listed = names + ([held] if held else [])
                    rng.shuffle(listed)
                fits = dict(unseen, **train)
                slots = [s for s in fits[task[0]] if all(s in fits[t] for t in task) and s[0] not in {head_noun(x) for x in listed}]
                if kind == "two":
                    slots = [s for s in slots if two_can_share(objects[task[0]], objects[task[1]], targets[s[0]], s[1])]
                if not slots or len({head_noun(x) for x in listed}) != len(listed):
                    continue
                target, relation = rng.choice(slots)
                phrase = f"{rng.choice(TARGET_WORDS)} {target}" if rng.random() < 0.5 else target
                text = clutter_sentence(rng, listed, task[0], phrase, relation, new_templates) if kind == "clutter" else two_sentence(rng, task[0], task[1], phrase, relation, new_templates)
                read = parse_v1(text)
                if not (read["ok"] and read["kind"] == kind and read["objects"] == listed and read["task"] == task and read["target"] == target and read["relation"] == relation) or text in texts or text in known:
                    continue
                if new_templates and template(dict(text=text, contract=dict(objects=listed, target=read["target_phrase"]))) in templates:
                    continue
                texts.add(text)
                items.append(dict(id=f"multi_{seed}_{len(items):04d}", kind=kind, bucket=bucket, text=text, contract=dict(objects=listed, task=task, target=read["target_phrase"], relation=relation), target_name=target,
                                  held_out_name=held, held_out_name_moves=bool(held and held in task), generator=dict(seed=seed)))
                made += 1
    sizes = dict(name=f"sizes for scenespec.multi.make_items seed {seed}", objects={x: objects[x] for t in items for x in t["contract"]["objects"]}, targets={t["target_name"]: targets[t["target_name"]] for t in items})
    return items, sizes, dict(training_names_available=len(train), held_out_names_available=len(unseen))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes_out", required=True)
    ap.add_argument("--new_templates", action="store_true", help="the second test set: only sentence templates that no v1 training row uses (other lead-ins, verbs and joins)")
    args = ap.parse_args()
    items, sizes, available = generate(args.n, args.seed, args.new_templates)
    Path(args.out).write_text("".join(json.dumps(t) + "\n" for t in items))
    Path(args.sizes_out).write_text(json.dumps(sizes, indent=1) + "\n")
    count = lambda **want: sum(all(t[k] == v for k, v in want.items()) for t in items)      # noqa: E731
    print(json.dumps(dict(items=len(items), seed=args.seed, by_cell={f"{b}, {k}": count(bucket=b, kind=k) for b in ("training_names", "held_out_name") for k in ("clutter", "two")},
                          held_out_name_moves=count(held_out_name_moves=True), objects_per_item=dict(sorted({c: sum(len(t["contract"]["objects"]) == c for t in items) for c in (2, 3, 4)}.items())), **available)))


if __name__ == "__main__":
    main()
