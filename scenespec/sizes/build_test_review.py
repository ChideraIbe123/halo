"""Write the review files for names that only the frozen test set needs: what each web page said, and one row
per name with empty corr_* columns for the reviewer to fill.

Reads the structured (JSON) Firecrawl extractions. Nothing here reads a model output.

    python -m scenespec.sizes.build_test_review --raw <dir> --queries scenespec/data/size_queries_test_v0.json --out scenespec/data/sizes_test_v0
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

from scenespec.sizes.build_reference import domain

CORRECTION_COLUMNS = ["corr_smallest_cm", "corr_middle_cm", "corr_largest_cm", "corr_height_cm", "corr_gripper_rule", "corr_confidence", "corr_note"]


def extents_cm(found):
    """Sorted extents a page's extraction gives, or None when fewer than two sizes were stated. A diameter stands in
    for the two horizontal extents it describes, so a page that gives only a diameter has no three sizes."""
    stated = [found.get(k) for k in ("length_cm", "width_cm", "height_cm")]
    values = [float(v) for v in stated if isinstance(v, (int, float)) and v > 0]
    diameter = found.get("diameter_cm")
    if isinstance(diameter, (int, float)) and diameter > 0:
        values += [float(diameter)] * min(2, 3 - len(values))      # the two extents across, never the third
    return sorted(values) if len(values) == 3 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True, help="path stem: writes <stem>_sources.csv and <stem>_review.csv")
    args = ap.parse_args()
    queries = json.loads(Path(args.queries).read_text())
    sources, by_name = [], {}
    for file in sorted(Path(args.raw).glob("test__*__checker_json.json")):
        record = json.loads(file.read_text())
        for page in record["response"]["data"].get("web", []):
            found = page.get("json") or {}
            extents = extents_cm(found)
            sources.append([record["name"], domain(page["url"]), found.get("item", ""), found.get("length_cm"), found.get("width_cm"), found.get("height_cm"), found.get("diameter_cm"),
                            "" if extents is None else " x ".join(f"{v:g}" for v in extents), (found.get("source_quote") or "").replace("\n", " ")[:300], page["url"].split("?srsltid")[0]])
            if extents is not None:
                by_name.setdefault(record["name"], {}).setdefault(domain(page["url"]), extents)
    with open(f"{args.out}_sources.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "site", "item_on_page", "length_cm", "width_cm", "height_cm", "diameter_cm", "sorted_extents_cm", "source_quote", "url"])
        writer.writerows(sources)
    with open(f"{args.out}_review.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "searched_as", "sources_with_three_sizes", "scraped_smallest_cm", "scraped_middle_cm", "scraped_largest_cm", "scraped_median_cm", "source_sites", *CORRECTION_COLUMNS])
        for name, phrase in queries["phrases"].items():
            rows = list(by_name.get(name, {}).values())
            spans = [f"{min(r[k] for r in rows):g} to {max(r[k] for r in rows):g}" for k in range(3)] if rows else ["", "", ""]
            median = " x ".join(f"{statistics.median(r[k] for r in rows):g}" for k in range(3)) if rows else ""
            writer.writerow([name, phrase, len(rows), *spans, median, " ".join(by_name.get(name, {})), *[""] * len(CORRECTION_COLUMNS)])
        for role, names in queries["skipped_no_referent"].items():
            for name, why in names.items():
                writer.writerow([f"{name} ({role[:-1]})", "not searched", 0, "", "", "", "", "", "", "", "", "", "", "", why])
    print(json.dumps(dict(pages=len(sources), pages_with_three_sizes=sum(bool(s[7]) for s in sources), names=len(queries["phrases"]),
                          names_with_three_sources=sum(len(v) >= 3 for v in by_name.values()), names_with_no_source=[n for n in queries["phrases"] if n not in by_name])))


if __name__ == "__main__":
    main()
