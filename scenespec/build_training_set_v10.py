"""Broad name set v10, step 6: training rows from the teacher's scenes. Build only; nothing is trained here.

Each sentence got three teacher answers with the plain prompt. An answer is kept when it passes stages 1 to 3
against the new auto labels and stage 4 where the controller gives a verdict; up to two different answers per
sentence. The row files are large and are written outside the repo; the summary stays in the repo.

    python -m scenespec.build_training_set_v10 --outputs <teacher outputs.json> --verified <verify_local output> --out_dir ~/Documents/Halo-Competition/broad_v10
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from scenespec.prompt import build_prompt
from scenespec.sizes.review_auto_v5 import held_out_names
from scenespec.spec import dump_spec, parse_spec

DATA = Path(__file__).parent / "data"
MAX_PER_TASK = 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("outputs", "verified", "out_dir"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    tasks = [json.loads(line) for line in (DATA / "broad_v10_tasks.jsonl").read_text().splitlines() if line.strip()]
    generated = json.loads(Path(args.outputs).expanduser().read_text())["outputs"]
    verdicts = {row["id"]: row for row in json.loads(Path(args.verified).expanduser().read_text())}
    pool = json.loads((DATA / "broad_v10_names.json").read_text())
    never = held_out_names() | set(pool["fresh_held_out"]) | set(pool["near_fresh_held_out"])
    rows, answers, reasons = [], collections.Counter(), collections.Counter()
    for task in tasks:
        verdict = verdicts.get(task["id"])
        if not verdict or verdict["unsupported"]:
            reasons[f"task not checked: {verdict['unsupported'] if verdict else 'no answers'}"] += 1
            continue
        kept = []
        for text, v in zip([generated[task["id"]]["greedy"], *generated[task["id"]]["sampled"]], verdict["answers"]):
            answers["answers"] += 1
            answers["stages_1_to_3"] += bool(v["passed"])
            ok = v["stage4"] is True or (v["stage4_unsupported"] and v["passed"])
            answers["all_judged_stages"] += bool(ok)
            if not ok:
                reasons[v["reason"].split(",")[0] or ("stage4:" + ",".join(v["stage4_failed"][:1]))] += 1
                continue
            spec = dump_spec(parse_spec(text))
            if spec not in kept and len(kept) < MAX_PER_TASK:
                kept.append(spec)
        rows += [dict(task, proposer="teacher", spec=json.loads(spec), checked_stages="1-3" if verdict["answers"][0]["stage4_unsupported"] else "1-4") for spec in kept]
    assert not {r["object_name"] for r in rows} & never
    out_dir = Path(args.out_dir).expanduser()
    with open(out_dir / "sft_broad_v10.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["text"], row["contract"])}, {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
    with open(out_dir / "sft_broad_v10_verified.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    per_name, per_task = collections.Counter(r["object_name"] for r in rows), collections.Counter(r["id"] for r in rows)
    names_with_tasks = {t["object_name"] for t in tasks}
    summary = dict(tasks=len(tasks), names_with_tasks=len(names_with_tasks), **answers, rows=len(rows), tasks_with_a_row=len(per_task), names_with_a_row=len(per_name), names_without_a_row=len(names_with_tasks) - len(per_name),
                   rows_per_name=dict(lowest=min(per_name.values()), median=sorted(per_name.values())[len(per_name) // 2], highest=max(per_name.values()), distribution=dict(sorted(collections.Counter(per_name.values()).items()))),
                   rows_in_new_wording=sum(bool(r.get("new_wording")) for r in rows), rows_by_checked_stages=dict(collections.Counter(r["checked_stages"] for r in rows)),
                   failed_answers_by_first_reason=dict(reasons.most_common(12)), files=[str(out_dir / "sft_broad_v10.jsonl"), str(out_dir / "sft_broad_v10_verified.jsonl")],
                   sha256=hashlib.sha256((out_dir / "sft_broad_v10.jsonl").read_bytes()).hexdigest())
    (DATA / "broad_v10_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
