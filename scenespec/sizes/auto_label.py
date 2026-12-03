"""Label object sizes for the pooled new names without a manual review, by the rule frozen in
project_logs/DECISIONS.md (2026-12-02, "Labeling rule frozen"). Saved answers only; nothing is called.

Per name: each of four sources (teacher, few-shot prompt, context hint, the tuned model) gives one estimate, the
per-extent median of its readable answers over the name's three sentences. A name gets a label when at least 3
of the 4 estimates agree pairwise within 50 percent on every sorted extent; the label is the per-extent median
of the largest agreeing group, and its range is the label plus or minus 25 percent. Auto-labeled ranges are
written to their own file and never mixed with reviewed ranges.

    python -m scenespec.sizes.auto_label --out scenespec/data/sizes_auto_v5
"""
import argparse
import collections
import csv
import itertools
import json
import random
import statistics
from pathlib import Path

from scenespec.analysis.hint_check import hint_extents_m
from scenespec.analysis.labeler import agree_label, written
from scenespec.prompt import clean_hint

DATA, RESULTS = Path(__file__).parents[1] / "data", Path(__file__).parents[1] / "results"
AGREE, RANGE = 0.50, 0.25
SOURCES = ("teacher", "fewshot", "hint", "tuned")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    load = lambda name: json.loads((RESULTS / name).read_text())["outputs"]      # noqa: E731
    answers = dict(teacher=load("teacher_gpt-6.2-sol_label_tasks_v5_outputs.json"), fewshot=load("hf/f_fewshot.json"), hint=load("hf/f_hint.json"), tuned=load("hf/f_v3u.json"))
    read = dict(teacher=written, fewshot=written, tuned=written, hint=lambda text: hint_extents_m(clean_hint(text)))
    tasks = collections.defaultdict(list)
    for line in (DATA / "label_tasks_v5.jsonl").read_text().splitlines():
        task = json.loads(line)
        tasks[task["object_name"]].append(task)
    pool = {c["name"]: c for c in json.loads((DATA / "name_pool_v5_trimmed.json").read_text())["names"] if c["final"]}
    rows, objects, agreeing = [], {}, collections.Counter()
    close = lambda a, b: all(max(x, y) / min(x, y) <= 1 + AGREE for x, y in zip(a, b))      # noqa: E731
    for name, group in sorted(tasks.items()):
        estimates = {}
        for source in SOURCES:
            got = [e for e in (read[source](answers[source][t["id"]]["greedy"]) for t in group) if e]
            estimates[source] = [statistics.median(e[k] for e in got) for k in range(3)] if got else None
        usable = [e for e in estimates.values() if e]
        size = max((len(g) for n in range(2, len(usable) + 1) for g in itertools.combinations(usable, n) if all(close(a, b) for a, b in itertools.combinations(g, 2))), default=1 if usable else 0)
        agreeing[size] += 1
        label = agree_label(list(estimates.values()), AGREE)
        row = dict(name=name, phrase=pool[name]["phrase"], source=pool[name]["source"], in_things=pool[name]["source"] == "things" or "things" in pool[name].get("also_in", []),
                   estimates=estimates, sources_agreeing=size, label=label)
        rows.append(row)
        if label:
            objects[name] = dict(rule="supported", low=[round(v * (1 - RANGE), 5) for v in label], high=[round(v * (1 + RANGE), 5) for v in label], label=[round(v, 5) for v in label],
                                 confidence="auto", headline=False, evidence="auto_label", phrase=pool[name]["phrase"], sources_agreeing=size, review="none: auto-labeled")
    labeled = [r for r in rows if r["label"]]
    Path(f"{args.out}.json").write_text(json.dumps(dict(name=Path(args.out).name, units="metres", rule=f"at least 3 of 4 estimates agree within {int(AGREE * 100)} percent on every sorted extent; "
                                                        f"label = per-extent median of the agreeing group; range = label plus or minus {int(RANGE * 100)} percent",
                                                        provenance="Auto-labeled from model estimates. NOT reviewed by a person and NOT a reference for scoring.", objects=objects), indent=1) + "\n")
    Path(f"{args.out}_estimates.json").write_text(json.dumps(rows, indent=1) + "\n")
    cm = lambda e: "" if e is None else " x ".join(f"{v * 100:.3g}" for v in e)      # noqa: E731
    sample = random.Random(20261203).sample(labeled, min(50, len(labeled)))
    with open(f"{args.out}_sample50.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "phrase", "teacher_cm", "fewshot_cm", "hint_cm", "v3u_cm", "sources_agreeing", "label_cm", "range_low_cm", "range_high_cm", "your_verdict"])
        for r in sorted(sample, key=lambda r: r["name"]):
            writer.writerow([r["name"], r["phrase"], *[cm(r["estimates"][s]) for s in SOURCES], r["sources_agreeing"], cm(r["label"]), cm(objects[r["name"]]["low"]), cm(objects[r["name"]]["high"]), ""])
    by = lambda test: f"{sum(1 for r in labeled if test(r))} of {sum(1 for r in rows if test(r))}"      # noqa: E731
    print(json.dumps(dict(names=len(rows), labeled=len(labeled), percent=round(100 * len(labeled) / len(rows), 1), sources_agreeing_within_50_percent=dict(sorted(agreeing.items())),
                          labeled_in_things=by(lambda r: r["in_things"]), labeled_not_in_things=by(lambda r: not r["in_things"]),
                          labeled_by_source={s: by(lambda r, s=s: r["source"] == s) for s in ("wordnet", "droid", "things", "lvis", "open_images")},
                          names_with_an_unreadable_source={s: sum(r["estimates"][s] is None for r in rows) for s in SOURCES}), indent=1))


if __name__ == "__main__":
    main()
