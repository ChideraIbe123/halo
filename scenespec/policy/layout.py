"""Layout sampler (not part of the judged eval): a verified scene with its positions and yaw redrawn at random.

The object, its size and the target (kind, footprint, half-width, height) stay as written. The object and target
positions are drawn uniformly over the spec's x and y bounds, redrawn up to 50 times until the checker's start gap
holds; the yaw is 0 for half the draws and uniform over the spec's range for the other half (the rules of the neutral
test, scenespec/policy/neutral.py). A resampled scene is kept only if it passes the check its source scene passed in
the scale run: stage 1, the stage 2 checks that need no size reference, and stage 3.

  pile   resample every scene of a file, record the scripted arm in each kept scene, and write a training pile

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.policy.layout pile --scenes <jsonl of {id, spec, relation}> --out <folder>
"""
import argparse
import collections
import json
import os
import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scenespec.geometry import Contract, check_geometry
from scenespec.spec import X_M, Y_M, YAW_RAD, SpecError, parse_spec

SEED, DRAWS, POSITION_TRIES, CHUNK = 20261211, 5, 50, 200
SIZE_CHECKS = ("object_size_plausible", "target_size_plausible")


def redraw(spec, relation, rng):
    """The spec (a dict) with new positions and yaw, or None when no position with the start gap was found."""
    out = json.loads(json.dumps(spec))
    out["object"]["yaw_rad"] = 0.0 if rng.random() < 0.5 else min(1.57, max(-1.57, round(rng.uniform(*YAW_RAD), 3)))          # 3 decimals, kept inside the spec's range
    contract = Contract("object", "target", relation, "object", "target")
    for _ in range(POSITION_TRIES):
        out["object"]["xy_m"], out["target"]["xy_m"] = [round(rng.uniform(*X_M), 3), round(rng.uniform(*Y_M), 3)], [round(rng.uniform(*X_M), 3), round(rng.uniform(*Y_M), 3)]
        if check_geometry(parse_spec(json.dumps(out)), contract, {"objects": {}, "targets": {}})["not_in_goal_at_start"]:
            return out
    return None


def passes(text, relation, menagerie):
    """The scale run's check with no size reference: stage 1, stage 2 without the two size checks, stage 3."""
    from scenespec.simcheck import check_sim      # noqa: PLC0415 - needs mujoco

    try:
        spec = parse_spec(text)
    except SpecError:
        return False
    geometry = check_geometry(spec, Contract("object", "target", relation, "object", "target"), {"objects": {}, "targets": {}})
    if not all(v is True for k, v in geometry.items() if k not in SIZE_CHECKS):
        return False
    return all(check_sim(spec, relation, menagerie)[0].values())


def one(job):
    """Resample one scene (up to DRAWS draws) and record the scripted arm in the kept scene."""
    from scenespec.compile import build_scene      # noqa: PLC0415
    from scenespec.policy.env import record      # noqa: PLC0415

    warnings.filterwarnings("ignore")
    rng, menagerie = random.Random(f"{SEED}:{job['id']}"), Path(job["menagerie"])
    for n in range(1, DRAWS + 1):
        new = redraw(json.loads(job["spec"]), job["relation"], rng)
        if new is not None and passes(json.dumps(new), job["relation"], menagerie):
            text = json.dumps(new)
            spec = parse_spec(text)
            checks, states, actions = record(build_scene(spec, menagerie), spec, job["relation"])
            ok = all(checks.values())
            return dict(id=job["id"], kept=True, draws=n, spec=text, relation=job["relation"], arm=ok, failed=[k for k, v in checks.items() if not v], states=states if ok else None, actions=actions if ok else None)
    return dict(id=job["id"], kept=False, draws=DRAWS)


def build_pile(scenes, out, menagerie):
    """Write <out>/scenes.jsonl (every kept resampled scene), <out>/chunk_*.npz (recordings where the arm succeeded) and
    <out>/summary.json; returns the summary."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [dict(id=s["id"], spec=s["spec"], relation=s["relation"], menagerie=str(menagerie)) for s in scenes]
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(one, jobs, chunksize=8))
    kept = [r for r in results if r["kept"]]
    recorded = [r for r in kept if r["arm"]]
    (out / "scenes.jsonl").write_text("".join(json.dumps(dict(id=r["id"], spec=r["spec"], relation=r["relation"], arm=r["arm"])) + "\n" for r in kept))
    for k in range(0, len(recorded), CHUNK):
        part = recorded[k: k + CHUNK]
        np.savez_compressed(out / f"chunk_{k // CHUNK:04d}.npz", ids=np.array([r["id"] for r in part]), ok=np.ones(len(part), bool), lengths=np.array([len(r["states"]) for r in part]),
                            states=np.concatenate([r["states"] for r in part]), actions=np.concatenate([r["actions"] for r in part]))
    summary = dict(sampler_seed=SEED, scenes=len(jobs), kept=len(kept), not_kept_after_5_draws=len(jobs) - len(kept), draws_used=dict(sorted(collections.Counter(r["draws"] for r in kept).items())),
                   scripted_arm_succeeded=len(recorded), arm_failed_checks=dict(collections.Counter(f for r in kept for f in r.get("failed", [])).most_common()),
                   yaw_0=sum(json.loads(r["spec"])["object"]["yaw_rad"] == 0 for r in kept), pairs=int(sum(len(r["states"]) for r in recorded)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("pile",))
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    scenes = [json.loads(line) for line in Path(args.scenes).read_text().splitlines() if line.strip()]
    print(json.dumps(build_pile(scenes, args.out, args.menagerie)))


if __name__ == "__main__":
    main()
