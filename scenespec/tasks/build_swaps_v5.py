"""Training tasks for the hand-checked auto-labeled names (v5): each name's reviewed phrase is swapped into real
training sentences, marked synthetic. The phrase is used in every sentence, because the bare pool word is often
another sense ("ton" for wonton). Standard library only; calls nothing.

    python -m scenespec.tasks.build_swaps_v5 --out scenespec/data/train_v5_new.jsonl
"""
import argparse
import collections
import json
from pathlib import Path

from scenespec.tasks.build_swaps import can_hold, order
from scenespec.tasks.parse import head_noun, parse

DATA = Path(__file__).parents[1] / "data"


def tasks_for(name, wording, sizes, donors, per_name):
    """Up to `per_name` swapped tasks for one name, one sentence per (target, relation) in turn."""
    by_slot = collections.defaultdict(list)
    for donor in sorted(donors, key=lambda d: order(name + d["id"])):
        phrase = donor["contract"]["object"]
        if donor["text"].count(phrase) != 1 or not can_hold(sizes["objects"][name], sizes["targets"][donor["target_name"]], donor["contract"]["relation"]):
            continue
        text = donor["text"].replace(phrase, wording)
        parsed = parse(text)
        if parsed.ok and parsed.object == head_noun(wording) and parsed.object_phrase == wording and parsed.target == donor["target_name"]:
            by_slot[(donor["target_name"], donor["contract"]["relation"])].append((text, donor, parsed))
    slots, out, seen = sorted(by_slot, key=lambda slot: order(name + "|".join(slot))), [], set()
    while len(out) < per_name and any(by_slot[s] for s in slots):
        for slot in slots:
            if len(out) < per_name and by_slot[slot]:
                text, donor, parsed = by_slot[slot].pop(0)
                if text not in seen:
                    seen.add(text)
                    out.append(dict(text=text, contract=dict(object=parsed.object_phrase, target=parsed.target_phrase, relation=parsed.relation), object_name=name, target_name=parsed.target,
                                    synthetic=True, swapped_from=donor["id"]))
    return [dict(id=f"train_v5_{name}_{k:02d}", **task, bucket="train", evidence="auto_label", confidence="auto", name_list="sizes_auto_v5_review") for k, task in enumerate(out)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", default=str(DATA / "sizes_auto_v5.json"))
    ap.add_argument("--targets", default=str(DATA / "sizes_v3_names_reviewed.json"), help="reviewed reference whose target ranges are used")
    ap.add_argument("--per_name", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes_out", default=str(DATA / "sizes_auto_v5_filter.json"), help="the row filter's reference: auto object ranges with the reviewed target ranges")
    args = ap.parse_args()
    auto, reviewed = json.loads(Path(args.auto).read_text()), json.loads(Path(args.targets).read_text())
    sizes = dict(name="sizes_auto_v5_filter", provenance=auto["provenance"], objects=auto["objects"], targets=reviewed["targets"])
    Path(args.sizes_out).write_text(json.dumps(sizes, indent=1) + "\n")
    donors = [json.loads(line) for line in (DATA / "train_v1.jsonl").read_text().splitlines() if line.strip()]
    rows, short = [], {}
    for name, ref in sorted(auto["objects"].items()):
        made = tasks_for(name, ref["sentence_phrase"], sizes, donors, args.per_name)
        rows += made
        if len(made) < args.per_name:
            short[name] = len(made)
    Path(args.out).write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps(dict(names=len(auto["objects"]), tasks=len(rows), names_short_of_target=short, targets=len({r["target_name"] for r in rows}))))


if __name__ == "__main__":
    main()
