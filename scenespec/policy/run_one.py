"""Load one trained arm policy and run it closed loop in one compiled scene, on the processor.

    python -m scenespec.policy.run_one --weights policies_v0/seed0/policy.npz --scene example_scene.json --menagerie <mujoco_menagerie at 370c4396>

The scene file holds {"spec": <scene spec JSON text>, "relation": "in" | "on"}. Prints one JSON line: the stage 4 checks,
success (every check true), where the object ended and the seconds taken.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from scenespec.compile import build_scene
from scenespec.policy.env import Mlp, run_policy
from scenespec.spec import parse_spec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="policy .npz (weights and normalizer stats)")
    ap.add_argument("--scene", required=True, help='JSON file: {"spec": ..., "relation": "in" | "on"}')
    ap.add_argument("--menagerie", required=True, help="folder of mujoco_menagerie at commit 370c4396")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    scene = json.loads(Path(args.scene).read_text())
    start = time.time()
    spec = parse_spec(scene["spec"])
    model = build_scene(spec, Path(args.menagerie))
    policy = Mlp(dict(np.load(args.weights)))
    checks, measured = run_policy(model, spec, scene["relation"], policy)
    print(json.dumps(dict(checks=checks, success=bool(checks) and all(checks.values()), **measured, seconds=round(time.time() - start, 1))))


if __name__ == "__main__":
    main()
