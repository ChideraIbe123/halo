"""Write the review file for YCB objects: every row of Table II (scenespec/data/ycb_table2.json) whose name is not
already in a list and survives the exclusion rule of the name pool, with sizes as printed. Training only.

The name of a row is the last word of its object name, singular ("Mustard Bottle" is a bottle).

    python -m scenespec.sizes.build_ycb_review --out scenespec/data/sizes_names_v3_ycb_review.csv
"""
import argparse
import collections
import csv
import json

from scenespec.tasks import parse as P
from scenespec.tasks.build_name_pool import DATA, blocked_names, why_dropped

COLUMNS = ["name", "ycb_objects", "ycb_published_mm", "ycb_mass", "rule_result", "corr_smallest_cm", "corr_middle_cm", "corr_largest_cm", "corr_height_cm", "corr_gripper_rule",
           "corr_confidence", "corr_note", "corr_evidence"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ycb = json.loads((DATA / "ycb_table2.json").read_text())
    referenced, blocked = set(json.loads((DATA / "sizes_v3_reviewed.json").read_text())["objects"]), blocked_names()
    pool = {p["name"] for p in json.loads((DATA / "name_pool_v3.json").read_text())["names"]}
    by = collections.defaultdict(list)
    for row in ycb["table"]:
        word = ycb["head_noun_exceptions"].get(row["object"]) or row["object"].lower().replace(",", "").split()[-1]
        by[word[:-1] if P.is_plural(word) else word].append(row)
    out = []
    for name, rows in by.items():
        reason = "in name_pool_v3, reviewed in sizes_names_v3_review.csv" if name in pool else why_dropped(name, blocked, referenced)
        out.append([name, " / ".join(r["object"] for r in rows), " / ".join(r["dims_mm"] for r in rows), " / ".join(r["mass"] for r in rows), f"dropped: {reason}" if reason else "kept"])
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(row + [""] * 8 for row in sorted(out, key=lambda r: (r[4] != "kept", r[0])))
    print(json.dumps(dict(names=len(out), kept=[r[0] for r in out if r[4] == "kept"], dropped=dict(collections.Counter(r[4].split(" \'")[0] for r in out if r[4] != "kept")))))


if __name__ == "__main__":
    main()
