"""The tasks base Gemma answers for v6: every task that has a row in sft_v5, except the five tasks that are the
few-shot prompt's own examples (the prompt would show the model its answer).

    python -m scenespec.tasks.build_gen_tasks_v6
"""
import json
from pathlib import Path

DATA = Path(__file__).parents[1] / "data"


def main():
    load = lambda name: [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]      # noqa: E731
    with_rows = {row["id"] for row in load("sft_v5_verified.jsonl")}
    examples = {row["id"] for row in load("fewshot_v0.jsonl")}
    tasks = [t for name in ("train_v1.jsonl", "train_v3_new.jsonl", "train_v5_new.jsonl") for t in load(name) if t["id"] in with_rows and t["id"] not in examples]
    assert len({t["id"] for t in tasks}) == len(tasks) == len(with_rows - examples)
    (DATA / "gen_tasks_v6.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    print(json.dumps(dict(tasks_with_rows=len(with_rows), fewshot_example_tasks_left_out=len(with_rows & examples), tasks=len(tasks), names=len({t["object_name"] for t in tasks}))))


if __name__ == "__main__":
    main()
