"""Write the review files for the new training names: one row per page read, and one row per name with proposed
ranges, quotes and the source count, plus empty corr_* columns for the reviewer. Calls nothing.

    python -m scenespec.sizes.build_names_review --readings <readings.jsonl> --pool scenespec/data/name_pool_v3.json --ycb scenespec/data/ycb_table2.json --out scenespec/data/sizes_names_v3
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.sizes.build_reference import domain
from scenespec.sizes.quoted import page_extents_cm

CORRECTION_COLUMNS = ["corr_smallest_cm", "corr_middle_cm", "corr_largest_cm", "corr_height_cm", "corr_gripper_rule", "corr_confidence", "corr_note", "corr_evidence"]


def span(values):
    return f"{min(values):g} to {max(values):g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("readings", "pool", "ycb", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    pool, ycb = [e for e in json.loads(Path(args.pool).read_text())["names"] if e.get("kept", True)], json.loads(Path(args.ycb).read_text())
    ycb_rows = {}
    for entry in ycb["table"]:          # a pool name that is a word of a YCB object name gets that row, as printed
        for word in entry["object"].lower().replace(",", "").split():
            for key in (word, word[:-1] if word.endswith("s") else word):
                ycb_rows.setdefault(key, dict(object=entry["object"], dims_mm=entry["dims_mm"]))
    by_name, sources, partial = {}, [], {}
    for line in Path(args.readings).read_text().splitlines():
        row = json.loads(line)
        got = page_extents_cm(row["reading"], row["excerpt"])
        quotes = " | ".join(m.get("quote", "") for m in row["reading"].get("measurements", []) if isinstance(m, dict))[:300]
        extents = got["extents_cm"]
        sources.append([row["name"], domain(row["url"]), got["item_measured"], "yes" if row["reading"].get("is_the_item_itself") is True else "no",
                        "" if extents is None else " x ".join(span(e) for e in extents), got["known"], "; ".join(got["rejected"]), quotes.replace("\n", " "), row["url"]])
        if extents is None and got["known"] and not got["rejected"]:
            partial.setdefault(row["name"], {}).setdefault(domain(row["url"]), quotes)      # the item itself, but fewer than three sizes
        if extents is not None:
            by_name.setdefault(row["name"], {}).setdefault(domain(row["url"]), (extents, quotes))      # one reading per site
    with open(f"{args.out}_sources.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "site", "item_on_page", "is_the_item", "sorted_extents_cm", "extents_supported", "rejected", "quotes", "url"])
        writer.writerows(sorted(sources))
    with open(f"{args.out}_review.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "searched_as", "name_source", "real_sentences", "other_droid_episodes", "pages_read", "sources_with_three_sizes", "prop_smallest_cm", "prop_middle_cm", "prop_largest_cm",
                         "prop_median_cm", "prop_gripper_rule", "source_sites", "quotes", "partial_sources", "partial_quotes", "ycb_published_mm", "sol_guess_cm (a guess, not a source)", *CORRECTION_COLUMNS])
        for entry in pool:
            name = entry["name"]
            kept = list(by_name.get(name, {}).values())
            lows = [[e[k][0] for e, _ in kept] for k in range(3)]
            highs = [[e[k][1] for e, _ in kept] for k in range(3)]
            proposed = [f"{min(lows[k]):g} to {max(highs[k]):g}" for k in range(3)] if kept else ["", "", ""]
            median = " x ".join(f"{statistics.median((e[k][0] + e[k][1]) / 2 for e, _ in kept):g}" for k in range(3)) if kept else ""
            rule = "" if not kept else ("object_too_wide_for_gripper" if min(lows[1]) / 100 > GRIPPER_MAX_WIDTH_M else "supported")
            row = ycb_rows.get(name)
            writer.writerow([name, entry.get("search_phrase", name), entry.get("source", "lvis"), entry.get("real_sentences", 0), entry.get("other_droid_episodes", 0), sum(s[0] == name for s in sources), len(kept), *proposed, median, rule,
                             " ".join(by_name.get(name, {})), " || ".join(q for _, q in kept)[:600], len(partial.get(name, {})), " || ".join(partial.get(name, {}).values())[:400], f"{row['object']}: {row['dims_mm']}" if row else "", entry.get("sol_guess", ""), *[""] * len(CORRECTION_COLUMNS)])
    names = {e["name"] for e in pool}
    print(json.dumps(dict(names=len(pool), pages_read=len(sources), pages_with_three_sizes=sum(bool(s[4]) for s in sources), pages_not_the_item=sum(s[3] == "no" for s in sources),
                          names_with_2_or_more_sources=sum(len(v) >= 2 for n, v in by_name.items() if n in names), names_with_1_source=sum(len(v) == 1 for n, v in by_name.items() if n in names),
                          names_with_no_source=sum(n not in by_name for n in names))))


if __name__ == "__main__":
    main()
