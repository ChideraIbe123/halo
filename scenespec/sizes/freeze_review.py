"""Turn the hand-reviewed size table into the checker's reference file.

The reviewed columns (corr_*) of sizes_v1_review.csv are the reference. They were reviewed by the participant
with Claude's help from general knowledge of object sizes; they are not measurements. The scraped ranges and
their source sites stay in the CSV beside them.

    python -m scenespec.sizes.freeze_review --review scenespec/data/sizes_v1_review.csv --out scenespec/data/sizes_v1_reviewed.json
"""
import argparse
import csv
import json
from pathlib import Path

REFERENCE_NAME = "sizes_v3_reviewed"
# Inner opening (diameter, cm) of narrow containers, reviewed by the participant on 2026-12-02. The table's extents
# include a handle or a flared rim, which is not the width something has to fit through.
TARGET_OPENING_CM = {"cup": (5.5, 9.0), "mug": (7.0, 9.0), "glass": (5.5, 8.5), "jar": (5.0, 9.0)}
# Reviewed ranges (cm) the participant changed after the table was frozen, each with its real-world reason. They
# replace the CSV's corr_* value for every method alike; the CSV keeps the earlier value.
REVIEWED_CHANGES_CM = {
    "bowl": dict(middle="10 to 30", largest="10 to 30", date="2026-12-02", reason="Large mixing and serving bowls are 28 to 30 cm across."),
    "spoon": dict(middle="2.5 to 6", date="2026-12-02", reason="The range already allows serving spoons up to 25 cm long, and their bowls are 5 to 6 cm wide."),
}
HEADLINE_CONFIDENCE = ("high", "medium")


def _range_m(text):
    """'4 to 12' (centimetres) as [0.04, 0.12]; a single number as a zero-width range."""
    parts = [float(p) / 100 for p in text.replace("to", " ").split()]
    if len(parts) not in (1, 2):
        raise ValueError(f"cannot read the range {text!r}")
    return [round(parts[0], 5), round(parts[-1], 5)]


def target_ranges(smallest, middle, largest, height):
    """half_m and height_m ranges of a name used as a target. The height says which extents are horizontal: when it
    is nearer the largest extent the thing stands tall and its footprint is smallest x middle, else middle x largest."""
    mid = lambda r: (r[0] + r[1]) / 2      # noqa: E731
    tall = abs(mid(height) - mid(largest)) < abs(mid(height) - mid(smallest))
    across = (smallest, middle) if tall else (middle, largest)
    return [round(across[0][0] / 2, 5), round(across[1][1] / 2, 5)], height


def add_test_review(path, objects, targets):
    """Add the names of the blind test review. `evidence` is the reviewer's mark: "sources" (two or more quoted
    sources fall inside the range), "one_source" or "reviewer_only". Names marked not_searched stay out: an object
    is recorded as excluded, a target gets no reference."""
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            name, _, role = row["name"].partition(" (")
            if name in objects and objects[name]["rule"] != "excluded" or name in targets:
                raise ValueError(f"{name}: already in the main review")
            common = dict(confidence=row["corr_confidence"], headline=row["corr_confidence"] in HEADLINE_CONFIDENCE, note=row["corr_note"], searched_as=row["searched_as"],
                          scraped_sources=row["source_sites"].split(), evidence=row["corr_evidence"], review="test_v0_blind")
            if row["corr_gripper_rule"] == "excluded":
                if role.startswith("object"):
                    objects[name] = dict(rule="excluded", low=[None] * 3, high=[None] * 3, **common)
                continue
            extents = [_range_m(row[f"corr_{k}_cm"]) for k in ("smallest", "middle", "largest")]
            objects[name] = dict(rule=row["corr_gripper_rule"], low=[e[0] for e in extents], high=[e[1] for e in extents], **common)
            half, height = target_ranges(*extents, _range_m(row["corr_height_cm"]))
            targets[name] = dict(half_m=half, height_m=height, **common)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test_review", help="the blind-reviewed table of names only the frozen test set needs; its names are added with their evidence mark")
    args = ap.parse_args()
    objects, targets = {}, {}
    with open(args.review, newline="") as f:
        for row in csv.DictReader(f):
            name, rule, confidence = row["name"], row["corr_gripper_rule"], row["corr_confidence"]
            common = dict(confidence=confidence, headline=confidence in HEADLINE_CONFIDENCE, note=row["corr_note"], searched_as=row["searched_as"],
                          scraped_sources=row["source_sites"].split(), scraped_usable=row["scraped_usable"] == "yes")
            if not row["corr_middle_cm"]:
                if rule != "excluded":
                    raise ValueError(f"{name}: no reviewed sizes and not excluded")
                objects[name] = dict(rule="excluded", low=[None] * 3, high=[None] * 3, **common)
                continue
            changed = REVIEWED_CHANGES_CM.get(name, {})
            if changed:
                common["reviewed_change"] = changed
            extents = [_range_m(changed.get(k, row[f"corr_{k}_cm"])) for k in ("smallest", "middle", "largest")]
            if rule:            # blank means the name is only ever a target
                objects[name] = dict(rule=rule, low=[e[0] for e in extents], high=[e[1] for e in extents], **common)
            half, height = target_ranges(*extents, _range_m(row["corr_height_cm"]))
            if name in TARGET_OPENING_CM:
                half = [round(v / 200, 5) for v in TARGET_OPENING_CM[name]]
            targets[name] = dict(half_m=half, height_m=height, **common)
    if args.test_review:
        add_test_review(args.test_review, objects, targets)
    out = dict(name=Path(args.out).stem, units="metres",
               provenance="Ranges reviewed by the participant with Claude's help from general knowledge of object sizes. Not measured. The scraped ranges and "
                          "source sites are kept beside them in sizes_v1_review.csv.",
               objects=objects, targets=targets)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(objects=len(objects), targets=len(targets), object_rules={r: sum(o["rule"] == r for o in objects.values()) for r in sorted({o["rule"] for o in objects.values()})},
                          headline_objects=sum(o["headline"] for o in objects.values()), headline_targets=sum(t["headline"] for t in targets.values()))))


if __name__ == "__main__":
    main()
