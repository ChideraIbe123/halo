"""Report-only: does the two-pass model follow its size hint? For each answer, whether the written object size is
within 15 percent of the hint on all three sorted extents, split by whether the hint itself lies inside the
reference range. Reads saved files only.

    python -m scenespec.analysis.hint_use --results <scored result files, comma separated> --outputs <two-pass outputs.json> --out scenespec/results/hint_use_v4.json
"""
import argparse
import collections
import json
from pathlib import Path

from scenespec.analysis.hint_check import hint_extents_m

CLOSE = 0.15
FOCUS = ("fork", "chopstick", "toothbrush", "cellar", "toy", "battery", "cutter")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("results", "outputs", "tasks", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    hints = {k: v["hint"] for k, v in json.loads(Path(args.outputs).read_text())["outputs"].items()}
    names = {json.loads(line)["id"]: json.loads(line)["object_name"] for file in args.tasks.split(",") for line in Path(file).read_text().splitlines() if line.strip()}
    rows = []
    for file in args.results.split(","):
        for r in json.loads(Path(file).read_text())["results"]:
            ref, hint = r["against_reference"], hint_extents_m(hints[r["id"]])
            if r["unsupported"] is not None or ref is None or hint is None:
                continue
            written, low, high = ref["object_sorted_m"], ref["object_reference_low"], ref["object_reference_high"]
            rows.append(dict(id=r["id"], group=r["group"], name=names[r["id"]], hint=hints[r["id"]], hint_m=hint, written_m=written, passed=r["passed"] is True,
                             hint_right=all(lo <= v <= hi for v, lo, hi in zip(hint, low, high)), size_right=all(lo <= v <= hi for v, lo, hi in zip(written, low, high)),
                             follows=all(abs(w - h) <= CLOSE * h for w, h in zip(written, hint))))

    def table(group):
        out = {}
        for label, right in (("hint_right", True), ("hint_wrong", False)):
            part = [r for r in group if r["hint_right"] is right]
            out[label] = dict(answers=len(part), follows_hint=sum(r["follows"] for r in part), percent_follows=round(100 * sum(r["follows"] for r in part) / len(part), 1) if part else None,
                              size_in_range=sum(r["size_right"] for r in part), passed=sum(r["passed"] for r in part))
        return out

    out = dict(close_means=f"all three sorted extents within {int(CLOSE * 100)} percent of the hint", answers_with_a_readable_hint=len(rows), all=table(rows),
               by_group={g: table([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
               focus_names={n: dict(table([r for r in rows if r["name"] == n]), hint=collections.Counter(r["hint"] for r in rows if r["name"] == n).most_common(1)[0][0],
                                    written=collections.Counter(tuple(r["written_m"]) for r in rows if r["name"] == n).most_common(1)[0][0]) for n in FOCUS}, rows=rows)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
