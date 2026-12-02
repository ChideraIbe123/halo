"""Build size references from the raw Firecrawl pages: a range per dimension, from independent web domains.

For each name, every page's dimension mentions are read into sorted extents (smallest, middle, largest) and a
height. Each domain contributes one value per dimension (its median). Values far from the median across domains
are dropped as outliers; the range is the lowest to the highest value kept. A name is `ok` only with
MIN_SOURCES domains overall and at least two for every extent; anything less is `low_confidence`.

The result is machine-read and meant to be corrected by hand through the review CSV.

    python -m scenespec.sizes.build_reference --raw <dir> --queries scenespec/data/size_queries_v1.json --tasks scenespec/data/droid_tasks_v0.jsonl --split scenespec/data/split_v0.json --out scenespec/data
"""
import argparse
import collections
import csv
import json
import re
import statistics
from pathlib import Path
from urllib.parse import urlparse

from scenespec.geometry import GRIPPER_MAX_WIDTH_M, SIZE_TOLERANCE
from scenespec.spec import SIZE_M

REFERENCE_NAME = "sizes_v1"
MIN_SOURCES = 3
OUTLIER_FACTOR = 2.5            # a domain's value is dropped when it is this many times above or below the median
VALID_M = (0.001, 0.8)
UNIT_M = {"mm": 0.001, "cm": 0.01, "in": 0.0254, "inch": 0.0254, "inches": 0.0254, '"': 0.0254, "”": 0.0254, "″": 0.0254}
UNIT = r"(mm|cm|inches|inch|in\b|\"|”|″)"
NUMBER = r"(\d+(?:[.,]\d{1,2})?)"
PART = rf"{NUMBER}\s*{UNIT}?\s*(?:[LWHDlwhd]\b)?"
TIMES = r"\s*(?:x|×|\*|by)\s*"
PRODUCT = re.compile(rf"(?<![\d.,/-]){PART}{TIMES}{PART}(?:{TIMES}{PART})?", re.I)
WORD_POSITION = {"diameter": "b", "width": "b", "wide": "b", "length": "c", "long": "c", "height": "h", "tall": "h", "high": "h", "deep": "h", "depth": "h"}
WORDS = "|".join(sorted(WORD_POSITION, key=len, reverse=True))
RANGE = rf"{NUMBER}(?:\s*(?:-|–|to)\s*{NUMBER})?"
WORD_FIRST = re.compile(rf"\b({WORDS})\b[^.\n|\d]{{0,25}}?{RANGE}\s*{UNIT}", re.I)
NUMBER_FIRST = re.compile(rf"(?<![\d.,/x×-]){RANGE}\s*{UNIT}[\s-]*(?:in\s+)?({WORDS})\b", re.I)
NOT_THE_THING = re.compile(r"packag|shipping|carton|case pack|pallet|label|box of|per case|master case|screen|display|resolution", re.I)


def domain(url):
    """The site a page belongs to, with national storefronts of one retailer folded together."""
    host = urlparse(url).netloc.lower()
    parts = [p for p in host.split(".") if p not in ("www", "m", "en", "tt")]
    for retailer in ("amazon", "ebay", "walmart", "ikea", "alibaba", "aliexpress"):
        if retailer in parts:
            return retailer
    return ".".join(parts)


def _metres(text, unit):
    value = float(text.replace(",", ".")) * UNIT_M[unit.lower()]
    return value if VALID_M[0] <= value <= VALID_M[1] else None


def read_page(text):
    """{position: metres} for one page, as ONE coherent reading: a, b, c are the sorted extents, h is a height.

    In order of trust: written "l x w x h" triples (the median one); else a diameter with a length or height (a
    cylinder); else "a x b" pairs (the two larger extents); else a lone diameter or length. Thickness words are
    ignored: on product pages they mostly describe a wall or a material."""
    triples, pairs, singles = [], [], collections.defaultdict(list)
    for m in PRODUCT.finditer(text):
        if NOT_THE_THING.search(text[max(0, m.start() - 60): m.end() + 30]):
            continue
        groups = m.groups()
        numbers, units = [g for g in groups[0::2] if g], [groups[k + 1] for k in range(0, 6, 2) if groups[k]]
        last = next((u for u in reversed(units) if u), None)
        if last is None:
            continue
        values = [_metres(n, u or last) for n, u in zip(numbers, units)]
        if None not in values:
            (triples if len(values) == 3 else pairs).append(values)
    for pattern, word_group in ((WORD_FIRST, 0), (NUMBER_FIRST, 3)):
        for m in pattern.finditer(text):
            if NOT_THE_THING.search(text[max(0, m.start() - 60): m.end() + 30]):
                continue
            groups = m.groups()
            word = groups[word_group].lower()
            low, high, unit = (groups[1], groups[2], groups[3]) if word_group == 0 else (groups[0], groups[1], groups[2])
            for number in (low, high):
                value = _metres(number, unit) if number else None
                if value is not None:
                    singles[WORD_POSITION[word]].append(value)
    median = statistics.median
    found = {}
    if singles["h"]:
        found["h"] = median(singles["h"])
    if triples:
        found.update(zip("abc", (median(v) for v in zip(*(sorted(t) for t in triples)))))
        found.setdefault("h", median(t[2] for t in triples))           # written as length x width x height
    elif singles["b"] and (singles["c"] or singles["h"]):
        across, along = median(singles["b"]), median(singles["c"] or singles["h"])
        found.update(zip("abc", sorted((across, across, along))))
    elif pairs:
        found.update(b=median(min(p) for p in pairs), c=median(max(p) for p in pairs))
    elif singles["b"]:
        found["round_only"] = median(singles["b"])
    elif singles["c"]:
        found["c"] = median(singles["c"])
    return found


def summarize(per_domain):
    """{position: {low, high, sources: [domain], dropped: [domain]}} from {position: {domain: value}}."""
    out = {}
    for position, values in per_domain.items():
        middle = statistics.median(values.values())
        kept = {d: v for d, v in values.items() if middle / OUTLIER_FACTOR <= v <= middle * OUTLIER_FACTOR}
        out[position] = dict(low=round(min(kept.values()), 4), high=round(max(kept.values()), 4), sources=sorted(kept), dropped=sorted(set(values) - set(kept)))
    return out


def object_status(entry):
    """supported, or why the gripper rule or the spec bounds exclude the name. None when there is no reference."""
    if entry is None or "b" not in entry["extents"]:
        return "no_reference"
    extents = entry["extents"]
    if extents["b"]["low"] > GRIPPER_MAX_WIDTH_M:
        return "object_too_wide_for_gripper"
    if "a" in extents and extents["a"]["high"] * (1 + SIZE_TOLERANCE) < SIZE_M[0]:
        return "object_thinner_than_spec_minimum"
    return "supported"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--flags", help="JSON of rows a reviewer suspects, copied into the review CSV")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    flags = json.loads(Path(args.flags).read_text())["flags"] if args.flags else {}
    phrases = json.loads(Path(args.queries).read_text())["phrases"]
    held_out = set(json.loads(Path(args.split).read_text())["held_out_objects"])
    with open(args.tasks) as f:
        tasks = [json.loads(line) for line in f]
    object_labels = collections.Counter(t["object"] for t in tasks)
    target_labels = collections.Counter(t["target"] for t in tasks)

    # {pool: {name: {position: {domain: [values]}}}}, and the page each domain's values came from
    values = {pool: collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list))) for pool in ("checker", "teacher")}
    pages = {pool: collections.defaultdict(dict) for pool in ("checker", "teacher")}
    queries = collections.defaultdict(set)
    for file in sorted(Path(args.raw).glob("*__*__*.json")):
        record = json.loads(file.read_text())
        pool = "checker" if record["pool"].startswith("checker") else "teacher"
        queries[record["name"]].add(record["query"])
        for page in record["response"]["data"].get("web", []):
            for position, number in read_page(page.get("markdown") or "").items():
                values[pool][record["name"]][position][domain(page["url"])].append(number)
                pages[pool][record["name"]].setdefault(domain(page["url"]), page["url"].split("?srsltid")[0])

    def build(pool, name, excluded=frozenset()):
        per_domain = {position: {d: statistics.median(v) for d, v in by_domain.items() if d not in excluded}
                      for position, by_domain in values[pool][name].items()}
        per_domain = {position: v for position, v in per_domain.items() if v}
        round_only = per_domain.pop("round_only", {})
        if round_only and not any(p in per_domain for p in "abc"):
            # every page gave a diameter and nothing else: a ball
            per_domain.update({position: dict(round_only) for position in "abc"})
        elif round_only:
            per_domain.setdefault("b", {}).update({d: v for d, v in round_only.items() if d not in per_domain.get("b", {})})
        if not per_domain:
            return None
        extents = summarize(per_domain)
        sources = sorted({d for e in extents.values() for d in e["sources"]})
        enough = len(sources) >= MIN_SOURCES and all(p in extents and len(extents[p]["sources"]) >= 2 for p in "abc")
        return dict(phrase=phrases.get(name), queries=sorted(queries[name]), confidence="ok" if enough else "low_confidence", n_sources=len(sources),
                    extents=extents, source_urls={d: pages[pool][name][d] for d in sources})

    checker = {name: build("checker", name) for name in sorted(values["checker"])}
    checker = {name: entry for name, entry in checker.items() if entry}
    # circularity: a teacher value may not come from a domain that bounds the same name, nor from any domain that
    # bounds a held-out object
    held_out_domains = {d for name in held_out if name in checker for d in checker[name]["source_urls"]}
    teacher, removed = {}, {}
    for name in sorted(values["teacher"]):
        if name in held_out:
            continue
        own = set(checker.get(name, {}).get("source_urls", {}))
        all_domains = {d for by_domain in values["teacher"][name].values() for d in by_domain}
        entry = build("teacher", name, excluded=own | held_out_domains)
        removed[name] = dict(teacher_domains=len(all_domains), removed_same_name=len(all_domains & own), removed_held_out=len((all_domains - own) & held_out_domains),
                             left=0 if entry is None else entry["n_sources"])
        if entry:
            teacher[name] = entry

    status = {name: object_status(checker.get(name)) for name in object_labels}
    label_counts, headline_counts = collections.Counter(), collections.Counter()
    for name, count in object_labels.items():
        label_counts[status[name]] += count
        if status[name] == "supported":
            headline_counts[checker[name]["confidence"]] += count
    suspect_labels = collections.Counter()
    for name, flag in flags.items():
        if name in object_labels and flag["flips"] != "none":
            suspect_labels[f"{status[name]} -> {flag['flips']}"] += object_labels[name]
    summary = dict(name=REFERENCE_NAME, min_sources=MIN_SOURCES, outlier_factor=OUTLIER_FACTOR, names_with_checker_reference=len(checker),
                   confidence=dict(collections.Counter(e["confidence"] for e in checker.values())),
                   object_names_by_status=dict(collections.Counter(status.values())), labels_by_object_status=dict(label_counts),
                   supported_labels_by_confidence=dict(headline_counts), labels_whose_status_a_reviewer_suspects=dict(suspect_labels), total_labels=sum(object_labels.values()),
                   teacher_names=len(teacher), teacher_sources_after_circularity_rule=removed)
    out = Path(args.out)
    (out / f"{REFERENCE_NAME}.json").write_text(json.dumps(dict(summary=summary, pool="checker", units="metres", names=checker,
                                                                    object_status={n: s for n, s in sorted(status.items()) if n in checker}), indent=1) + "\n")
    (out / "sizes_teacher_v1.json").write_text(json.dumps(dict(pool="teacher", units="metres", names=teacher), indent=1) + "\n")
    cm = lambda e, p: f"{e['extents'][p]['low'] * 100:g} to {e['extents'][p]['high'] * 100:g} ({len(e['extents'][p]['sources'])})" if p in e["extents"] else ""      # noqa: E731
    with open(out / f"{REFERENCE_NAME}_review.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "searched_as", "object_labels", "target_labels", "confidence", "sources", "smallest_cm (n)", "middle_cm (n)", "largest_cm (n)", "height_cm (n)",
                         "gripper_rule", "suspect", "source_sites", "your_correction"])
        for name in sorted(checker, key=lambda n: -(object_labels[n] + target_labels[n])):
            e = checker[name]
            writer.writerow([name, e["phrase"], object_labels[name], target_labels[name], e["confidence"], e["n_sources"], cm(e, "a"), cm(e, "b"), cm(e, "c"), cm(e, "h"),
                             status.get(name, ""), flags.get(name, {}).get("why", ""), " ".join(e["source_urls"]), ""])
    print(json.dumps({k: v for k, v in summary.items() if k != "teacher_sources_after_circularity_rule"}, indent=1))


if __name__ == "__main__":
    main()
