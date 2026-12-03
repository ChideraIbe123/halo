"""Auto-labels for the second name pool (v6). Saved answers only; nothing is called.

Rule (project_logs/DECISIONS.md, 2026-12-02): a name gets a label when the teacher's estimate is readable and at
least one other source agrees with it within 50 percent on every sorted extent; the label is the per-extent
median of the teacher and every source that agrees with it. Each source's estimate for a name is the per-extent
median of its readable answers over the name's three sentences. Every source read the name with its definition.
The file lists every name, those where all four sources agree first; it is not a reference for scoring.

    python -m scenespec.sizes.auto_label_v6 --out scenespec/data/sizes_auto_v6_estimates.json
"""
import argparse
import collections
import itertools
import json
from pathlib import Path

from scenespec.analysis.hint_check import hint_extents_m
from scenespec.analysis.label_rules import SOURCES, close, median_of
from scenespec.analysis.labeler import written
from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.prompt import clean_hint
from scenespec.sizes.review_auto_v5 import make_range, teacher_label

DATA, RESULTS = Path(__file__).parents[1] / "data", Path(__file__).parents[1] / "results"
LIMIT = 500


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    load = lambda name: json.loads((RESULTS / name).read_text())["outputs"]      # noqa: E731
    answers = dict(teacher=load("teacher_gpt-6.2-sol_label_tasks_v6_outputs.json"), fewshot=load("hf/g_fewshot.json"), hint=load("hf/g_hint.json"), tuned=load("hf/g_v3u.json"))
    read = dict(teacher=written, fewshot=written, tuned=written, hint=lambda text: hint_extents_m(clean_hint(text)))
    tasks = collections.defaultdict(list)
    for line in (DATA / "label_tasks_v6.jsonl").read_text().splitlines():
        task = json.loads(line)
        tasks[task["object_name"]].append(task)
    pool = {c["name"]: c for c in json.loads((DATA / "name_pool_v6.json").read_text())["names"]}
    rows = []
    for name, group in tasks.items():
        estimates = {}
        for source in SOURCES:
            got = [e for e in (read[source](answers[source][t["id"]]["greedy"]) for t in group) if e]
            estimates[source] = median_of(got) if got else None
        usable = [e for e in estimates.values() if e]
        size = max((len(g) for n in range(2, len(usable) + 1) for g in itertools.combinations(usable, n) if all(close(a, b) for a, b in itertools.combinations(g, 2))), default=1 if usable else 0)
        label, sources = teacher_label(estimates)
        row = dict(name=name, phrase=pool[name]["phrase"], source=pool[name]["source"], in_things=pool[name]["source"] == "things", definition=pool[name]["definition"], pool_part=pool[name]["part"],
                   estimates=estimates, sources_agreeing=size, label=label, label_sources=sources if label else [])
        if label:
            row["range_low"], row["range_high"] = make_range(label)
            row["gripper_can_hold"] = label[1] * 0.75 <= GRIPPER_MAX_WIDTH_M          # the range's low middle extent fits the gripper
        rows.append(row)
    rows.sort(key=lambda r: (r["label"] is None, -r["sources_agreeing"], -len(r["label_sources"]), r["name"]))
    labeled = [r for r in rows if r["label"]]
    rows = labeled[:LIMIT] + [r for r in rows if not r["label"]]
    Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps(dict(names=len(tasks), labeled=len(labeled), written_labeled=min(len(labeled), LIMIT), percent=round(100 * len(labeled) / len(tasks), 1),
                          sources_agreeing=dict(sorted(collections.Counter(r["sources_agreeing"] for r in rows).items())),
                          labeled_by_group_size=dict(sorted(collections.Counter(len(r["label_sources"]) for r in labeled).items())),
                          labeled_by_part=dict(collections.Counter(r["pool_part"] for r in labeled)), labeled_by_source=dict(collections.Counter(r["source"] for r in labeled)),
                          labeled_gripper_cannot_hold=sum(not r["gripper_can_hold"] for r in labeled),
                          names_with_an_unreadable_source={s: sum(r["estimates"][s] is None for r in rows) for s in SOURCES}), indent=1))


if __name__ == "__main__":
    main()
