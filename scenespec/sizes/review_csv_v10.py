"""Review files for the broad name set and the fresh set. Calls nothing; reads saved evidence.

  pick       draw 60 labeled names of the broad set at random (fixed seed) and write the list the evidence
             finder reads.
  handcheck  the 60 names with their five estimates, label, range and the evidence pages' links and sizes.
  fresh      the fresh set's 40 names for the participant's review: sentences, accepted pages with links and
             quotes, rejected pages, and a proposed low and high per sorted extent. Proposal: the smallest
             page value minus 15 percent to the largest plus 15 percent, at least 3 mm either side. The corr_*
             columns are empty: the participant fills them. Nothing is scored on this set before that.

    python -m scenespec.sizes.review_csv_v10 pick --out <names.json>
    python -m scenespec.sizes.review_csv_v10 handcheck --evidence <evidence.json> --out scenespec/data/broad_v10_handcheck60.csv
    python -m scenespec.sizes.review_csv_v10 fresh --evidence scenespec/data/fresh_v0_evidence.json --out scenespec/data/fresh_v0_review.csv
"""
import argparse
import collections
import csv
import json
import random
import statistics
from pathlib import Path

from scenespec.geometry import GRIPPER_MAX_WIDTH_M

DATA = Path(__file__).parents[1] / "data"
SEED, SAMPLE, WIDEN, FLOOR_CM = 20261203, 60, 0.15, 0.3


def middles(page):
    return [round((lo + hi) / 2, 2) for lo, hi in page["extents_cm"]]


def partial_text(e):
    """The pages that are about the object and give one or two quote-supported sizes: link, item, sizes with quotes."""
    return " | ".join(f"{x['url']} [{x['item']}]: " + ", ".join(f"{k} {v['cm'][0]:g}" + (f" to {v['cm'][1]:g}" if v["cm"][1] != v["cm"][0] else "") + f" cm (\"{v['quote']}\")" for k, v in x["sizes"].items())
                      for x in e.get("partial", []))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("pick", "handcheck", "fresh"))
    ap.add_argument("--evidence", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    size = lambda values: " x ".join(f"{v:g}" for v in values) if values else ""      # noqa: E731
    if args.step == "pick":
        labeled = sorted((r for r in json.loads((DATA / "broad_v10_labels.json").read_text())["names"] if r["label_cm"]), key=lambda r: r["name"])
        picked = random.Random(SEED).sample(labeled, min(SAMPLE, len(labeled)))
        Path(args.out).write_text(json.dumps(dict(names=[dict(name=r["name"], phrase=r["phrase"]) for r in sorted(picked, key=lambda r: r["name"])]), indent=1) + "\n")
        print(len(picked))
        return
    evidence = {r["name"]: r for r in json.loads(Path(args.evidence).read_text())["names"]}
    if args.step == "handcheck":
        labels = {r["name"]: r for r in json.loads((DATA / "broad_v10_labels.json").read_text())["names"]}
        inside = 0
        with open(args.out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "phrase", "source", "definition", "estimate_1_cm", "estimate_2_cm", "estimate_3_cm", "estimate_4_cm", "estimate_5_cm", "agreeing", "label_cm", "range_low_cm", "range_high_cm",
                             "pages_accepted", "web_median_cm", "web_median_inside_range", "page_links", "page_sizes_cm", "partial_pages (one or two sizes)", "pages_rejected", "check_ok (fill in)", "check_note (fill in)"])
            for name in sorted(evidence):
                r, e = labels[name], evidence[name]
                web = [statistics.median(middles(p)[k] for p in e["accepted"]) for k in range(3)] if e["accepted"] else None
                ok = None if web is None else all(lo <= v <= hi for v, lo, hi in zip(web, r["range_low_cm"], r["range_high_cm"]))
                inside += ok is True
                writer.writerow([name, r["phrase"], r["source"], r["definition"], *[size(x) for x in r["estimates_cm"]], r["agreeing"], size(r["label_cm"]), size(r["range_low_cm"]), size(r["range_high_cm"]),
                                 len(e["accepted"]), size(web), "" if ok is None else "yes" if ok else "no", " | ".join(p["url"] for p in e["accepted"]), " | ".join(size(middles(p)) for p in e["accepted"]), partial_text(e),
                                 " | ".join(f"{x['url']} ({x['reason']})" for x in e["rejected"]), "", ""])
        print(json.dumps(dict(names=len(evidence), with_a_three_size_page=sum(bool(e["accepted"]) for e in evidence.values()), web_median_inside_label_range=inside,
                              with_any_page_stating_a_size=sum(bool(e["accepted"] or e.get("partial")) for e in evidence.values()))))
        return
    pool = {c["name"]: c for c in json.loads((DATA / "broad_v10_names.json").read_text())["names"]}
    sentences = collections.defaultdict(list)
    for line in (DATA / "fresh_v0.jsonl").read_text().splitlines():
        task = json.loads(line)
        sentences[task["object_name"]].append(task["text"])
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "phrase", "source", "definition", "sentence_1", "sentence_2", "sentence_3", "pages_accepted", "prop_smallest_cm", "prop_middle_cm", "prop_largest_cm", "prop_gripper_rule",
                         "page_1", "page_2", "page_3", "page_sizes_cm", "page_items", "quotes", "partial_pages (one or two sizes)", "pages_rejected", "corr_smallest_cm", "corr_middle_cm", "corr_largest_cm", "corr_gripper_rule", "corr_note"])
        for name in sorted(evidence):
            e, c, texts = evidence[name], pool[name], sentences.get(name, [])
            proposed, rule = ["", "", ""], ""
            if e["accepted"]:
                for k in range(3):
                    low, high = min(p["extents_cm"][k][0] for p in e["accepted"]), max(p["extents_cm"][k][1] for p in e["accepted"])
                    proposed[k] = f"{max(0.5, min(low * (1 - WIDEN), low - FLOOR_CM)):.3g} to {min(30.0, max(high * (1 + WIDEN), high + FLOOR_CM)):.3g}"
                rule = "supported" if min(p["extents_cm"][1][0] for p in e["accepted"]) * (1 - WIDEN) / 100 <= GRIPPER_MAX_WIDTH_M else "object_too_wide_for_gripper"
            links = [p["url"] for p in e["accepted"]] + ["", "", ""]
            writer.writerow([name, c["phrase"], c["source"], c["definition"], *(texts + ["", "", ""])[:3], len(e["accepted"]), *proposed, rule, *links[:3], " | ".join(size(middles(p)) for p in e["accepted"]),
                             " | ".join(p["item"] for p in e["accepted"]), " | ".join("; ".join(p["quotes"]) for p in e["accepted"]),
                             partial_text(e),
                             " | ".join(f"{x['url']} ({x['reason']})" for x in e["rejected"]), "", "", "", "", ""])
    print(json.dumps(dict(names=len(evidence), with_three_pages_stating_a_size=sum(len(e["accepted"]) + len(e.get("partial", [])) >= 3 for e in evidence.values()), with_a_proposed_range=sum(bool(e["accepted"]) for e in evidence.values()),
                          with_no_page=sum(not e["accepted"] and not e.get("partial") for e in evidence.values()))))


if __name__ == "__main__":
    main()
