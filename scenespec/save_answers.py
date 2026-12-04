"""Generation only: the answers the eval command (scenespec/eval.py) would generate for a task file, saved without
scoring, so no size reference has to be on the GPU machine. Same code path as the eval command (eval.generate).

    python -m scenespec.save_answers --data <tasks.jsonl> --out <answers.json> [--adapter <folder or repo>] [--self_splice] [--donor_vote]
"""
import argparse
import json
from pathlib import Path

from scenespec.eval import DATA, MODEL, REVISION, generate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--self_splice", action="store_true")
    ap.add_argument("--donor_vote", action="store_true")
    args = ap.parse_args()
    tasks = [json.loads(line) for line in Path(args.data).read_text().splitlines() if line.strip()]
    names = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    splice = dict(strength=0.5, names=names) if args.self_splice or args.donor_vote else None
    donors = dict(names=names, think_tokens=4096, fewshot_batch_size=4, examples=[json.loads(line) for line in (DATA / "fewshot_v0.jsonl").read_text().splitlines() if line.strip()]) if args.donor_vote else None
    answers, seconds = generate(tasks, MODEL, REVISION, args.adapter, args.seed, 8, 256, False, None, splice, donors)
    Path(args.out).write_text(json.dumps(dict(data=args.data, adapter=args.adapter or None, seed=args.seed, outputs=answers, seconds=seconds), indent=1) + "\n")
    print(json.dumps(dict(tasks=len(tasks), seconds=seconds)))


if __name__ == "__main__":
    main()
