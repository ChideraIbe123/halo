"""Export the rescored answer pool as one file for RL work: every distinct parsable answer saved for the v3u
training tasks (the teacher's and base Gemma's with a few-shot prompt, the candidates of build_training_set_v9),
rescored on stages 1 to 3 against the references the training rows were filtered with. Training tasks only.

One JSON line per answer: id, prompt, answer, passed, first_failed_check, object_size_m, failed_checks, source,
object_name, target_name.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.rl_pool
"""
import argparse
import collections
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

from scenespec import geometry
from scenespec.build_training_set_v6 import filter_sizes
from scenespec.build_training_set_v9 import DATA, RESULTS, SOURCES, check_chunk
from scenespec.prompt import build_prompt
from scenespec.sizes.review_auto_v5 import held_out_names

OUT = RESULTS / "rl_pool_v0.jsonl"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    tasks = {}
    for line in (DATA / "sft_v3u_verified.jsonl").read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            tasks.setdefault(row["id"], row)
    assert not {t["object_name"] for t in tasks.values()} & held_out_names()
    sizes, candidates = filter_sizes(), collections.OrderedDict()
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
    items = [(text, geometry.Contract(object_name=tasks[i]["object_name"], target_name=tasks[i]["target_name"], **tasks[i]["contract"])) for i, text in keys]
    with ProcessPoolExecutor(10) as pool:
        verdicts = [v for chunk in pool.map(check_chunk, [dict(items=items[k: k + 60], sizes=sizes, menagerie=args.menagerie) for k in range(0, len(items), 60)]) for v in chunk]
    count = collections.Counter()
    with open(OUT, "w") as f:
        for (task_id, text), verdict in zip(keys, verdicts):
            task, spec = tasks[task_id], json.loads(text)
            first = None if verdict["passed"] else verdict["failed"][0] if verdict["stage1"] and verdict["failed"] else verdict["reason"]
            size = spec.get("object", {}).get("size_m") if isinstance(spec.get("object"), dict) else None
            count[candidates[task_id, text], bool(verdict["passed"])] += 1
            f.write(json.dumps(dict(id=task_id, prompt=build_prompt(task["text"], task["contract"]), answer=text, passed=bool(verdict["passed"]), first_failed_check=first, object_size_m=size,
                                    failed_checks=verdict["failed"], source=candidates[task_id, text], object_name=task["object_name"], target_name=task["target_name"])) + "\n")
    print(json.dumps(dict(rows=len(keys), tasks=len({i for i, _ in keys}), counts={f"{s}_{'passed' if p else 'failed'}": n for (s, p), n in sorted(count.items())}, bytes=OUT.stat().st_size,
                          sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
