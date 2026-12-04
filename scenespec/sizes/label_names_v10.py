"""Broad name set v10, steps 3 and 4: size labels from five independent teacher estimates, and their calibration
against the reviewed ranges. Paid: OpenAI calls at high reasoning effort, cached outside the repo.

Each of five rounds asks for every name once, in batches of 25 drawn afresh per round; an estimate is one typical
value in cm for each of the three sorted extents. A name keeps a label when at least four of its five estimates
agree pairwise within 1.5 times on every extent; the label is the per-extent median of the agreeing estimates and
its range the v5 tolerance (plus or minus 25 percent, or 3 mm where larger, clipped to the spec's limits).
The labels filter training rows only. They are never a reference for scoring dev, dev2 or test.

    python -m scenespec.sizes.label_names_v10 calibration --cache ~/Documents/Halo-Competition/broad_v10 --out scenespec/results/broad_v10_calibration.json
    python -m scenespec.sizes.label_names_v10 broad --cache ~/Documents/Halo-Competition/broad_v10 --out scenespec/data/broad_v10_labels.json [--limit 100]
"""
import argparse
import collections
import itertools
import json
import random
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.sizes.review_auto_v5 import make_range
from scenespec.tasks.build_name_pool_v10 import DATA, lvis, read_wordnet, things
from scenespec.teacher.paid import OverCap, chat, spent

MODEL, BUDGET, CAP = "gpt-6.2-sol", "part7", 750.0
ROUNDS, BATCH, NEED, WITHIN = 5, 25, 4, 1.5
PROMPT = """For each named thing below, with its definition where there is one, give the typical size of ONE such thing.

Context: these are everyday things small enough to be picked up from a table. Where the name is an animal or a vehicle, it is a toy one.

Answer with one JSON object: {{"items": [{{"name": "...", "smallest_cm": number, "middle_cm": number, "largest_cm": number}}]}}
with one entry per name, in the same order. The three numbers are the extents of the box that encloses a typical one, sorted smallest to largest, in centimetres: one typical value each, not a range.

{names}"""


def ask_rounds(items, cache_file):
    """{phrase: [estimate in metres or None] * ROUNDS}; asks only batches not in the cache. Returns also dollars spent now."""
    done = {}
    if cache_file.exists():
        for line in cache_file.read_text().splitlines():
            row = json.loads(line)
            done[row["key"]] = row["answer"]
    jobs = []
    for k in range(ROUNDS):
        order = sorted(items, key=lambda c: c["phrase"])
        random.Random(1000 + k).shuffle(order)
        jobs += [(f"{k}|" + "|".join(c["phrase"] for c in order[i: i + BATCH]), k, order[i: i + BATCH]) for i in range(0, len(order), BATCH)]
    lock, before = threading.Lock(), spent(BUDGET)

    def one(job):
        key, _, batch = job
        try:
            text, _ = chat(MODEL, PROMPT.format(names="\n".join(f"- {c['phrase']}" + (f": {c['definition']}" if c["definition"] else "") for c in batch)), BUDGET, CAP, max_tokens=20000, effort="high")
            answer = {str(i["name"]).lower().strip(): [i.get("smallest_cm"), i.get("middle_cm"), i.get("largest_cm")] for i in json.loads(text)["items"]}
        except OverCap as error:
            print("cap:", error)
            return
        except (RuntimeError, ValueError, KeyError, TypeError) as error:
            print("failed:", key[:60], str(error)[:160])
            return
        with lock:
            done[key] = answer
            with cache_file.open("a") as f:
                f.write(json.dumps(dict(key=key, answer=answer)) + "\n")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, [job for job in jobs if job[0] not in done]))
    estimates = collections.defaultdict(lambda: [None] * ROUNDS)
    for key, k, batch in jobs:
        for c in batch:
            values = (done.get(key) or {}).get(c["phrase"])
            if values and all(isinstance(v, (int, float)) and v > 0 for v in values):
                estimates[c["phrase"]][k] = sorted(v / 100 for v in values)
    return {c["phrase"]: estimates[c["phrase"]] for c in items}, spent(BUDGET) - before


def label(estimates):
    """(label in metres or None, number of agreeing estimates): the largest group that agrees pairwise within 1.5 times."""
    usable = [e for e in estimates if e]
    close = lambda a, b: all(max(x, y) / min(x, y) <= WITHIN for x, y in zip(a, b))      # noqa: E731
    for size in range(len(usable), 0, -1):
        for group in itertools.combinations(usable, size):
            if all(close(a, b) for a, b in itertools.combinations(group, 2)):
                return ([statistics.median(e[k] for e in group) for k in range(3)] if size >= NEED else None), size
    return None, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=("calibration", "broad"))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="label only the first names (a sample for the estimate)")
    ap.add_argument("--lists", default="~/Documents/Halo-Competition/external_lists")
    args = ap.parse_args()
    cache = Path(args.cache).expanduser()
    cm = lambda e: None if e is None else [round(v * 100, 2) for v in e]      # noqa: E731
    if args.set == "calibration":
        lists = Path(args.lists).expanduser()
        reviewed = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["objects"]
        train = json.loads((DATA / "train_names_v3u.json").read_text())["names"]
        dev = sorted({json.loads(line)["object_name"] for line in (DATA / "dev_unseen_v0.jsonl").read_text().splitlines() if line.strip()})
        synsets, lemmas = read_wordnet(lists / "wn31" / "dict" / "data.noun")
        definitions = {}
        for phrase, definition in list(things(lists / "things_concepts.tsv")) + list(lvis(lists / "lvis_v1_categories.txt")):          # LVIS wins where both have the name
            definitions[phrase] = definition
        items = []
        for group, names in (("training", train), ("dev", dev)):
            for name in names:
                phrase = reviewed[name].get("searched_as") or name
                items.append(dict(name=name, group=group, phrase=phrase, definition=definitions.get(phrase) or (synsets[sorted(lemmas[phrase])[0]][1] if phrase in lemmas else "")))
        estimates, dollars = ask_rounds(items, cache / "labels_calibration.jsonl")
        rows = []
        for c in items:
            got, agreeing = label(estimates[c["phrase"]])
            ref = reviewed[c["name"]]
            inside = None if got is None else all(lo <= v <= hi for v, lo, hi in zip(got, ref["low"], ref["high"]))
            rows.append(dict(c, estimates_cm=[cm(e) for e in estimates[c["phrase"]]], agreeing=agreeing, label_cm=cm(got), reviewed_low_cm=cm(ref["low"]), reviewed_high_cm=cm(ref["high"]), inside=inside))
        part = lambda g: [r for r in rows if g in (r["group"], "all")]      # noqa: E731
        summary = {g: dict(names=len(part(g)), labeled=sum(r["label_cm"] is not None for r in part(g)), inside=sum(r["inside"] is True for r in part(g)),
                           percent_of_labeled_inside=round(100 * sum(r["inside"] is True for r in part(g)) / max(1, sum(r["label_cm"] is not None for r in part(g))), 1)) for g in ("training", "dev", "all")}
        out = dict(name="broad_v10_calibration", note="The labeler of the broad name set on names with a reviewed range. Report only; no reference is changed.", model=f"openai: {MODEL}, reasoning effort high",
                   rule=f"{NEED} of {ROUNDS} estimates within {WITHIN} times on every extent; label = median of the agreeing ones", dollars_this_run=round(dollars, 2), dollars_per_name=round(dollars / len(items), 4) if dollars else None,
                   summary=summary, gate_90_percent_passed=summary["all"]["percent_of_labeled_inside"] >= 90, outside=[r["name"] for r in rows if r["inside"] is False], unlabeled=[r["name"] for r in rows if r["label_cm"] is None], names=rows)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps({k: v for k, v in out.items() if k != "names"}, indent=1))
        return
    pool = json.loads((DATA / "broad_v10_names.json").read_text())
    items = [c for c in pool["names"] if c["role"] == "train"]
    items = items[: args.limit] if args.limit else items
    estimates, dollars = ask_rounds(items, cache / "labels_broad.jsonl")
    heads = {**json.loads((DATA / "sizes_auto_v5.json").read_text())["objects"], **json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["objects"]}          # read only, to compare
    rows, objects = [], {}
    for c in items:
        got, agreeing = label(estimates[c["phrase"]])
        row = dict(name=c["name"], phrase=c["phrase"], head=c["head"], keyed_by=c["keyed_by"], source=c["source"], definition=c["definition"], estimates_cm=[cm(e) for e in estimates[c["phrase"]]], agreeing=agreeing, label_cm=cm(got))
        if got:
            low, high = make_range(got)
            row["range_low_cm"], row["range_high_cm"] = cm(low), cm(high)
            head = heads.get(c["head"]) if c["keyed_by"] == "phrase" else None
            if head and head.get("low") and None not in head["low"] + head["high"]:
                row["inside_head_noun_range"] = all(lo <= v <= hi for v, lo, hi in zip(got, head["low"], head["high"]))
            objects[c["name"]] = dict(rule="supported", low=low, high=high, label=[round(v, 5) for v in got], phrase=c["phrase"], head=c["head"], keyed_by=c["keyed_by"], confidence="auto", headline=False, evidence="auto_label_v10",
                                      label_rule=f"{agreeing} of {ROUNDS} teacher estimates within {WITHIN} times", **({"inside_head_noun_range": row["inside_head_noun_range"]} if "inside_head_noun_range" in row else {}))
        rows.append(row)
    by_key = lambda key: [r for r in rows if r["keyed_by"] == key]      # noqa: E731
    summary = dict(names=len(items), labeled=len(objects), percent=round(100 * len(objects) / len(items), 1), agreeing=dict(sorted(collections.Counter(r["agreeing"] for r in rows).items())),
                   by_key={key: dict(names=len(by_key(key)), labeled=sum(bool(r["label_cm"]) for r in by_key(key))) for key in ("head noun", "phrase")},
                   phrase_keyed_labels_with_a_head_noun_range=sum("inside_head_noun_range" in r for r in rows), phrase_keyed_labels_inside_it=sum(r.get("inside_head_noun_range") is True for r in rows),
                   labeled_by_source=dict(collections.Counter(r["source"] for r in rows if r["label_cm"])), dollars_this_run=round(dollars, 2))
    Path(args.out).write_text(json.dumps(dict(name="broad_v10_labels", provenance="Auto-labeled from five teacher estimates. For filtering training rows only. NOT a reference for scoring dev, dev2 or test.",
                                              model=f"openai: {MODEL}, reasoning effort high", summary=summary, names=rows), indent=1) + "\n")
    if not args.limit:
        targets = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["targets"]
        (DATA / "broad_v10_sizes_filter.json").write_text(json.dumps(dict(name="broad_v10_sizes_filter", provenance="broad_v10 auto object ranges with the reviewed target ranges. For filtering training rows only. NOT a reference for scoring dev, dev2 or test.",
                                                                           objects=objects, targets=targets), indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
