"""One clip of a learned policy doing a task in a scene, drawn like the gallery pictures (looks only; the physics is
the box scene). Needs mujoco, a GL backend and OpenCV.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.policy.clip --scenes <scenes.jsonl> --id <scene id> --weights <policy.npz> --out scenespec/media/policy_v0_clip.mp4
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from scenespec.analysis import look
from scenespec.policy.env import Mlp, run_policy
from scenespec.spec import parse_spec

FPS = 15


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="learned policy, object name never seen in its training")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    row = next(r for r in (json.loads(line) for line in Path(args.scenes).read_text().splitlines() if line.strip()) if r["id"] == args.id)
    task = dict(id=row["id"], text=row["task"], object_name=row["object_name"], target_name=row["target"].split()[-1], contract=dict(object=row["object"], target=row["target"], relation=row["relation"]))
    scene = look.Scene(parse_spec(row["spec"]), task, Path(args.menagerie), tag=args.tag, mesh="looks")
    frames = []
    checks, _ = run_policy(scene.model, scene.spec, row["relation"], Mlp(dict(np.load(args.weights))), on_frame=lambda m, d: frames.append(scene.shot(d)))
    scene.close()
    frames = frames[::2]
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (look.WIDTH, look.HEIGHT))
    for frame in frames:
        writer.write(cv2.cvtColor(np.asarray(frame)[..., :3], cv2.COLOR_RGB2BGR))
    writer.release()
    print(json.dumps(dict(id=row["id"], task=row["task"], object_name=row["object_name"], success=all(checks.values()), checks=checks, frames=len(frames), bytes=Path(args.out).stat().st_size, mesh=scene.has_mesh)))


if __name__ == "__main__":
    main()
