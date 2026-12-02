"""Report-only: how often the base model's size hint lies inside the reviewed reference range, by object name, for
unseen and for training names. Reads saved hints only.

A hint is read as three numbers in centimetres ("about 15 x 2 x 2 cm"; a range such as 10-12 counts as its middle;
millimetres are converted). Sorted, each must lie inside the reference range of that extent.

    python -m scenespec.analysis.hint_check --tasks scenespec/data/hint_check_v0.jsonl --hints scenespec/results/gemma_base_hints_v0.json \\
        --sizes scenespec/data/sizes_v3_names_reviewed.json --out scenespec/results/hint_check_v0.json
"""
import argparse
import collections
import json
import re
from pathlib import Path

from scenespec.prompt import clean_hint

NUMBER = r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|to)\s*(\d+(?:\.\d+)?))?"


def hint_extents_m(hint):
    """Three sorted extents in metres read from a hint line, or None when it does not hold exactly three sizes."""
    found = re.findall(NUMBER, hint)
    if len(found) != 3:
        return None
    scale = 0.001 if re.search(r"\bmm\b|millimet", hint) and not re.search(r"\bcm\b|centimet", hint) else 0.01
    return sorted((float(a) + float(b or a)) / 2 * scale for a, b in found)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tasks", "hints", "sizes", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    hints, sizes = json.loads(Path(args.hints).read_text())["outputs"], json.loads(Path(args.sizes).read_text())["objects"]
    by_name, rows = collections.defaultdict(list), []
    for task in tasks:
        hint = clean_hint(hints[task["id"]]["greedy"])
        extents, ref = hint_extents_m(hint), sizes[task["object_name"]]
        inside = None if extents is None else [lo <= v <= hi for v, lo, hi in zip(extents, ref["low"], ref["high"])]
        row = dict(id=task["id"], set=task["hint_set"], name=task["object_name"], text=task["text"], hint=hint, read_m=extents, inside=inside, all_inside=bool(inside) and all(inside),
                   reference=[ref["low"], ref["high"]])
        rows.append(row)
        by_name[(task["hint_set"], task["object_name"])].append(row)
    share = lambda group: dict(hints=len(group), readable=sum(r["read_m"] is not None for r in group), inside=sum(r["all_inside"] for r in group),      # noqa: E731
                               percent_inside=round(100 * sum(r["all_inside"] for r in group) / len(group), 1))
    out = dict(sets={s: dict(share([r for r in rows if r["set"] == s]), names=len({r["name"] for r in rows if r["set"] == s}),
                             names_with_every_hint_inside=sum(all(r["all_inside"] for r in g) for (s2, _), g in by_name.items() if s2 == s),
                             names_with_no_hint_inside=sum(not any(r["all_inside"] for r in g) for (s2, _), g in by_name.items() if s2 == s),
                             per_extent_inside={k: sum(bool(r["inside"]) and r["inside"][i] for r in rows if r["set"] == s) for i, k in enumerate(("smallest", "middle", "largest"))})
                     for s in ("unseen", "training")},
               by_name={f"{s}:{n}": dict(share(g), example=g[0]["hint"], reference=g[0]["reference"]) for (s, n), g in sorted(by_name.items())}, rows=rows)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["sets"], indent=1))
    for key, v in out["by_name"].items():
        if key.startswith("unseen"):
            print(key, f"{v['inside']}/{v['hints']}", "|", v["example"], "| ref", v["reference"])


if __name__ == "__main__":
    main()
