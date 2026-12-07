"""Run trained policies closed loop on this machine (the same code the Modal job runs), for the validation part.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.policy.run_local --scenes <scenes.jsonl> --split scenespec/policy/split_v0.json --set validation --weights <a.npz,b.npz> --out <rows.json> [--limit N]
"""
import argparse
import collections
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def one(job):
    from scenespec.compile import build_scene      # noqa: PLC0415 - mujoco is needed only in the workers
    from scenespec.policy.env import Mlp, run_policy      # noqa: PLC0415
    from scenespec.spec import parse_spec      # noqa: PLC0415

    warnings.filterwarnings("ignore")
    spec = parse_spec(job["spec"])
    model = build_scene(spec, Path(job["menagerie"]))
    rows = []
    for path in job["weights"]:
        checks, measured = run_policy(model, spec, job["relation"], Mlp(dict(np.load(path))))
        rows.append(dict(id=job["id"], policy=Path(path).stem, success=all(checks.values()), failed=[k for k, v in checks.items() if not v], **measured))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--set", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    by_id = {r["id"]: r for r in (json.loads(line) for line in Path(args.scenes).read_text().splitlines() if line.strip())}
    ids = json.loads(Path(args.split).read_text())[args.set]
    jobs = [dict(id=i, spec=by_id[i]["spec"], relation=by_id[i]["relation"], menagerie=args.menagerie, weights=args.weights.split(",")) for i in (ids[: args.limit] if args.limit else ids)]
    with ProcessPoolExecutor(6) as pool:
        rows = [row for part in pool.map(one, jobs, chunksize=4) for row in part]
    Path(args.out).write_text(json.dumps(rows) + "\n")
    for name in sorted({r["policy"] for r in rows}):
        mine = [r for r in rows if r["policy"] == name]
        print(name, sum(r["success"] for r in mine), "of", len(mine), dict(collections.Counter(f for r in mine for f in r["failed"])))


if __name__ == "__main__":
    main()
