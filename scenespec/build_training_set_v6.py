"""Build training sets v6a and v6b from base Gemma's own checked answers, on the tasks of sft_v5.

Base Gemma (few-shot prompt with the earlier examples, no adapter) wrote one greedy and three sampled answers for
every task that has a row in sft_v5. An answer is kept when it passes stages 1 to 3 against the size reference
the task's v5 rows were filtered with; stage 4 is recorded on the row.

- v6a, self first: per task up to 3 different passing Gemma answers, greedy first; a task with no passing Gemma
  answer keeps its v5 rows.
- v6b, self only: the passing Gemma answers and nothing else.

    python -m scenespec.build_training_set_v6 --outputs <gen shard files, comma separated> --verified <verify_local output>
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from scenespec import checker, geometry
from scenespec.build_training_set_v2 import MAX_PER_TASK
from scenespec.prompt import build_prompt
from scenespec.run_pilot import failure_causes
from scenespec.sizes.review_auto_v5 import held_out_names
from scenespec.spec import dump_spec, parse_spec

DATA = Path(__file__).parent / "data"
SELF = "gemma_base_fewshot_self"


def filter_sizes():
    """The references the v5 rows were filtered with, in one table: the reviewed ranges for the v3u names and the
    hand-checked auto ranges for the v5 names. For filtering training rows only."""
    reviewed, auto = (json.loads((DATA / name).read_text()) for name in ("sizes_v3_names_reviewed.json", "sizes_auto_v5_filter.json"))
    assert reviewed["targets"] == auto["targets"] and not set(reviewed["objects"]) & set(auto["objects"]) and not reviewed.get("task_overrides")
    return dict(name="sizes_train_filter_v6", provenance="sizes_v3_names_reviewed objects plus sizes_auto_v5_filter objects. For filtering training rows only. NOT a reference for scoring dev, dev2 or test.",
                objects={**reviewed["objects"], **auto["objects"]}, targets=reviewed["targets"])


def write(stem, rows):
    with open(f"{stem}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["text"], row["contract"])}, {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
    with open(f"{stem}_verified.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    count = lambda key: dict(collections.Counter(str(r[key]) for r in rows).most_common())      # noqa: E731
    tasks_by = collections.defaultdict(set)
    for row in rows:
        tasks_by[row["proposer"]].add(row["id"])
    per_name = collections.Counter(r["object_name"] for r in rows)
    return dict(rows=len(rows), tasks=len({r["id"] for r in rows}), object_names=len(per_name), rows_by_source=count("proposer"), tasks_by_source={k: len(v) for k, v in tasks_by.items()},
                rows_by_checked_stages=count("checked_stages"), rows_per_name=dict(lowest=min(per_name.values()), highest=max(per_name.values())),
                sha256=hashlib.sha256(Path(f"{stem}.jsonl").read_bytes()).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--verified", required=True)
    args = ap.parse_args()
    load = lambda name: [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]      # noqa: E731
    v5 = load("sft_v5_verified.jsonl")
    v5_by_task = collections.OrderedDict()
    for row in v5:
        v5_by_task.setdefault(row["id"], []).append(row)
    generated = {}
    for file in args.outputs.split(","):
        generated.update(json.loads(Path(file).read_text())["outputs"])
    verdicts = {row["id"]: row for row in json.loads(Path(args.verified).read_text())}
    assert set(generated) == set(verdicts) and set(generated) <= set(v5_by_task) and not any(v["unsupported"] for v in verdicts.values())
    sizes, own, causes, answers = filter_sizes(), {}, collections.Counter(), collections.Counter()
    for task_id, verdict in verdicts.items():
        first, kept = v5_by_task[task_id][0], []
        texts = [generated[task_id]["greedy"], *generated[task_id]["sampled"]]
        for kind, text, v in zip(["greedy"] + ["sampled"] * (len(texts) - 1), texts, verdict["answers"]):
            answers[kind] += 1
            answers[f"{kind}_passed"] += bool(v["passed"])
            if v["passed"]:
                spec = dump_spec(parse_spec(text))
                if spec not in [k["spec_text"] for k in kept] and len(kept) < MAX_PER_TASK:
                    kept.append(dict({k: first[k] for k in ("id", "text", "contract", "object_name", "target_name")}, proposer=SELF, spec=json.loads(spec), spec_text=spec, answer=kind,
                                     **{k: first.get(k) for k in ("new_name", "synthetic", "evidence", "confidence", "name_list")},
                                     checked_stages="1-4" if v["stage4"] is True else "1-3"))
        own[task_id] = [{k: v for k, v in row.items() if k != "spec_text"} for row in kept]
        if not kept:          # why the greedy answer failed, by the checker's stage 1 and 2 report or the stage 3 verdict
            g = verdict["answers"][0]
            contract = geometry.Contract(object_name=first["object_name"], target_name=first["target_name"], **first["contract"])
            report = checker.check_output(texts[0], contract, sizes)
            for cause in (["sim"] if g["reason"].startswith("stage3:") else failure_causes(dict(reason=report["reason"], checks=report.get("checks", {}), detail=report.get("detail", "")))):
                causes[cause] += 1
    v6b = [row for task_id in v5_by_task for row in own.get(task_id, [])]
    v6a = [row for task_id, rows in v5_by_task.items() for row in (own.get(task_id) or rows)]
    held = held_out_names()
    assert not {r["object_name"] for r in v6a} & held
    names = collections.defaultdict(set)
    for task_id in verdicts:
        names[v5_by_task[task_id][0]["object_name"]].add(bool(own[task_id]))
    none = sorted(n for n, flags in names.items() if True not in flags)
    summary = dict(tasks_in_sft_v5=len(v5_by_task), tasks_asked=len(verdicts), tasks_left_out_as_fewshot_examples=len(v5_by_task) - len(verdicts), answers=dict(answers),
                   tasks_with_a_passing_gemma_answer=sum(bool(r) for r in own.values()), names_asked=len(names), names_with_a_passing_gemma_answer=len(names) - len(none), names_with_none=none,
                   failure_causes_of_the_greedy_answer_where_no_answer_passes=dict(causes.most_common()),
                   passing_answers_per_task=dict(sorted(collections.Counter(len(r) for r in own.values()).items())),
                   v6a=write(DATA / "sft_v6a", v6a), v6b=write(DATA / "sft_v6b", v6b))
    (DATA / "sft_v6_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
