"""Build training set v4 for the two-pass idea: the rows of an earlier set with one more prompt line, the size hint
the BASE model gave for that task's object. The answers are unchanged. Nothing here calls a model.

The hint is whatever base Gemma said, right or wrong; no reference size is written into a prompt. The model is meant
to learn to use a good hint and to correct a bad one.

    python -m scenespec.build_training_set_v4 --rows scenespec/data/sft_v3_verified.jsonl --hints <hint outputs.json> --out scenespec/data/sft_v4
"""
import argparse
import hashlib
import json
from pathlib import Path

from scenespec.prompt import build_prompt, clean_hint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("rows", "hints", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.rows).read_text().splitlines() if line.strip()]
    hints = {task: clean_hint(answer["greedy"]) for task, answer in json.loads(Path(args.hints).read_text())["outputs"].items()}
    missing = sorted({row["id"] for row in rows} - {task for task, hint in hints.items() if hint})
    if missing:
        raise SystemExit(f"{len(missing)} tasks have no hint, for example {missing[:3]}: generate hints for every training task first")
    stem = Path(args.out)
    with open(f"{stem}.jsonl", "w") as f, open(f"{stem}_verified.jsonl", "w") as g:
        for row in rows:
            hint = hints[row["id"]]
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["text"], row["contract"], hint)}, {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
            g.write(json.dumps(dict(row, hint=hint)) + "\n")
    print(json.dumps(dict(rows=len(rows), tasks=len({row["id"] for row in rows}), sha256=hashlib.sha256(Path(f"{stem}.jsonl").read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
