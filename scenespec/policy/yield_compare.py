"""Yield comparison of the policy test (DECISIONS.md, 2026-12-07): one policy per pile of usable recordings.

    python -m scenespec.policy.yield_compare --pile name=<recordings folder>[:<ids.json>] ... --out <folder>

A pile is a folder of chunk_*.npz; with ids, only those scene ids are taken from it. Writes <out>/<name>.npz.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from scenespec.policy.train import load, train


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pile", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out, report = Path(args.out), {}
    out.mkdir(parents=True, exist_ok=True)
    for pile in args.pile:
        name, _, where = pile.partition("=")
        folder, _, ids = where.partition(":")
        data, _ = load(folder)
        chosen = [i for i in json.loads(Path(ids).read_text()) if i in data] if ids else sorted(data)
        states, actions = np.concatenate([data[i][0] for i in chosen]), np.concatenate([data[i][1] for i in chosen])
        start = time.time()
        weights, _ = train(states, actions, 0, "cpu")
        np.savez(out / f"{name}.npz", **weights)
        report[name] = dict(recordings=len(chosen), pairs=len(states), seconds=round(time.time() - start, 1))
        print(name, report[name], flush=True)
    (out / "yield_training.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
