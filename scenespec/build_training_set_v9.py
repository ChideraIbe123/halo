"""Build training set v9, advantage-conditioned: the v3u rows as positives, plus failed answers as negatives.

Positives: the 7,767 v3u rows, each prompt ending with "Advantage: positive".
Negatives: for the same tasks, saved answers of the teacher and of base Gemma with a few-shot prompt that are
parsable JSON and fail stages 1 to 3 (rescored here against the references the rows were filtered with). At most 2
per task: the nearest miss first, then the nearest miss with a different first failed check, else the next
nearest. Their prompt ends with "Advantage: negative, <first failed check>".
Nearness: an answer inside the bounds before one outside; fewer failed checks first; then the distance, which
for a size check is how far the worst extent lies beyond its range edge (relative) and 0.5 for any other check.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.build_training_set_v9
"""
import argparse
import collections
import hashlib
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec import geometry
from scenespec.build_training_set_v6 import filter_sizes
from scenespec.prompt import ADVANTAGE_NEGATIVE, ADVANTAGE_POSITIVE, build_prompt
from scenespec.sizes.review_auto_v5 import held_out_names

DATA, RESULTS = Path(__file__).parent / "data", Path(__file__).parent / "results"
SOURCES = {"teacher": ["teacher_gpt-6.2-sol_train_v1_outputs.json", "teacher_gpt-6.2-sol_train_v3_new_outputs.json", "teacher_gpt-6.2-sol_fewshot_v1_train_v2_reask_outputs.json",
                       "teacher_gpt-6.2-sol_fewshot_v1_train_v3_new_reask_outputs.json"],
           "gemma_base_fewshot": ["hf/j0_gen.json", "hf/j1_gen.json", "hf/j2_gen.json", "hf/j3_gen.json", "hf/e_fewshot.json", "gemma_base_fewshot_v1_train_v2_part0.json",
                                  "gemma_base_fewshot_v1_train_v2_part140.json", "gemma_base_fewshot_v1_train_v3_new.json"]}
WORDS = {"kind_matches_relation": "target kind", "graspable_width": "grasp width", "object_fits_target": "fit", "not_in_goal_at_start": "overlap at start",
         "object_size_plausible": "object size", "target_size_plausible": "target size", "compiles": "does not compile"}
MAX_PER_TASK, OTHER_DISTANCE = 2, 0.5


def beyond(value, low, high):
    return max(low / value, value / high) - 1 if not low <= value <= high else 0.0


def check_chunk(job):
    from scenespec import checker, simcheck      # noqa: PLC0415 - imported in the worker

    warnings.filterwarnings("ignore")
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(job["menagerie"]))      # noqa: E731
    out = []
    for text, contract in job["items"]:
        report = checker.check_output(text, contract, job["sizes"], sim=sim)
        out.append(dict(passed=report["passed"], stage1=report["stage1"], reason=report["reason"], failed=[k for k, ok in report["checks"].items() if ok is not True]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    positives = [json.loads(line) for line in (DATA / "sft_v3u_verified.jsonl").read_text().splitlines() if line.strip()]
    tasks = {row["id"]: row for row in positives}
    sizes = filter_sizes()
    candidates = collections.OrderedDict()          # (task id, canonical JSON) -> source; the teacher's copy wins a tie
    for source, files in SOURCES.items():
        for file in files:
            for task_id, entry in json.loads((RESULTS / file).read_text())["outputs"].items():
                if task_id not in tasks:
                    continue
                for text in [entry.get("greedy"), *(entry.get("sampled") or [])]:
                    try:
                        spec = json.loads(text)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(spec, dict):
                        candidates.setdefault((task_id, json.dumps(spec)), source)
    keys = list(candidates)
    contract = lambda t: geometry.Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"])      # noqa: E731
    items = [(text, contract(tasks[task_id])) for task_id, text in keys]
    with ProcessPoolExecutor(10) as pool:
        verdicts = [v for chunk in pool.map(check_chunk, [dict(items=items[k: k + 60], sizes=sizes, menagerie=args.menagerie) for k in range(0, len(items), 60)]) for v in chunk]
    per_task, seen = collections.defaultdict(list), collections.Counter()
    for (task_id, text), verdict in zip(keys, verdicts):
        seen[candidates[task_id, text], "passed" if verdict["passed"] else "failed"] += 1
        if verdict["passed"]:
            continue
        task, spec = tasks[task_id], json.loads(text)
        if not verdict["stage1"]:
            cause, distance = verdict["reason"].split(":", 1)[1].replace("_", " "), OTHER_DISTANCE
        else:
            cause, distance = WORDS.get(verdict["failed"][0], verdict["failed"][0].replace("_", " ")), 0.0
            for check in verdict["failed"]:
                if check == "object_size_plausible":
                    ref = sizes["objects"][task["object_name"]]
                    distance = max(distance, max(beyond(v, lo, hi) for v, lo, hi in zip(sorted(spec["object"]["size_m"]), ref["low"], ref["high"])))
                elif check == "target_size_plausible":
                    ref = sizes["targets"][task["target_name"]]
                    distance = max(distance, beyond(spec["target"]["half_m"], *ref["half_m"]), beyond(spec["target"]["height_m"], *ref["height_m"]))
                else:
                    distance = max(distance, OTHER_DISTANCE)
        per_task[task_id].append(dict(order=(not verdict["stage1"], len(verdict["failed"]) or 1, distance), cause=cause, failed=verdict["failed"] or [verdict["reason"]], distance=round(distance, 4),
                                      source=candidates[task_id, text], spec=spec))
    negatives = []
    for task_id in tasks:
        ranked = sorted(per_task.get(task_id, []), key=lambda c: c["order"])
        chosen = ranked[:1]
        if ranked:
            other = next((c for c in ranked[1:] if c["cause"] != ranked[0]["cause"]), None) or (ranked[1] if len(ranked) > 1 else None)
            chosen += [other] if other else []
        for c in chosen[:MAX_PER_TASK]:
            negatives.append(dict({k: tasks[task_id][k] for k in ("id", "text", "contract", "object_name", "target_name")}, proposer=c["source"], spec=c["spec"], advantage="negative", cause=c["cause"],
                                  failed_checks=c["failed"], distance_beyond_range=c["distance"]))
    rows = [dict(row, advantage="positive") for row in positives] + negatives
    assert not {r["object_name"] for r in rows} & held_out_names()
    line = lambda r: ADVANTAGE_POSITIVE if r["advantage"] == "positive" else ADVANTAGE_NEGATIVE.format(cause=r["cause"])      # noqa: E731
    with open(DATA / "sft_v9.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["text"], row["contract"], last_line=line(row))}, {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
    with open(DATA / "sft_v9_verified.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with_negative = {r["id"] for r in negatives}
    size_near = [r for r in negatives if r["cause"] in ("object size", "target size") and len(r["failed_checks"]) == 1]
    summary = dict(rows=len(rows), rows_by_label=dict(positive=len(positives), negative=len(negatives)), tasks=len(tasks), tasks_with_no_negative=len(tasks) - len(with_negative),
                   tasks_with_two_negatives=sum(n == 2 for n in collections.Counter(r["id"] for r in negatives).values()),
                   tasks_whose_two_negatives_have_different_causes=sum(len(c) == 2 for c in collections.defaultdict(set, {i: {r["cause"] for r in negatives if r["id"] == i} for i in with_negative}).values()),
                   negatives_by_cause=dict(collections.Counter(r["cause"] for r in negatives).most_common()), negatives_by_source=dict(collections.Counter(r["proposer"] for r in negatives).most_common()),
                   negatives_failing_one_size_check_only=dict(rows=len(size_near), within_10_percent=sum(r["distance_beyond_range"] <= 0.10 for r in size_near), within_20_percent=sum(r["distance_beyond_range"] <= 0.20 for r in size_near)),
                   candidate_answers=dict(distinct=len(keys), **{f"{s}_{k}": n for (s, k), n in sorted(seen.items())}), names_with_a_negative=len({r["object_name"] for r in negatives}),
                   sha256=hashlib.sha256((DATA / "sft_v9.jsonl").read_bytes()).hexdigest())
    (DATA / "sft_v9_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
