"""Pictures and clips for the writeup, made on this machine from saved answers. No model is run.

Pictures: for 12 dev tasks picked by a fixed rule, the compiled scene of tuned v3's answer beside base Gemma's.
Rule: the dev tasks in order of the SHA-256 of "media_v0:<task id>", taking the first 4 of each bucket (seen object,
unseen object, unseen pair) for which both answers are valid specs, so both scenes can be built.
Clips: the scripted arm doing the task in v3's scene, for the first picture task of each bucket whose v3 answer
passes stage 4, plus the next such task in the same order, 4 in all.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.media --out scenespec/media
"""
import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path

import cv2
import mujoco
import numpy as np

from scenespec.compile import build_scene
from scenespec.controller import run_controller
from scenespec.spec import SpecError, parse_spec

DATA, RESULTS = Path(__file__).parents[1] / "data", Path(__file__).parents[1] / "results"
WIDTH, HEIGHT, CLIP_FPS = 480, 360, 20
GROUPS = ("seen_object", "unseen_object", "unseen_pair")
WORDS = {"object_size_plausible": "object size", "target_size_plausible": "target size", "object_fits_target": "object does not fit", "not_in_goal_at_start": "starts in the goal",
         "graspable_width": "too wide to grasp", "kind_matches_relation": "wrong target kind", "out_of_bounds": "out of bounds"}


def camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.42, 0.0, 0.22)
    cam.distance, cam.azimuth, cam.elevation = 1.55, 140.0, -24.0
    return cam


def picture(model, data, label):
    """One RGB frame of the scene with a caption strip under it."""
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    renderer.update_scene(data, camera())
    frame = renderer.render().copy()
    renderer.close()
    strip = np.full((34, WIDTH, 3), 255, np.uint8)
    cv2.putText(strip, label[:62], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([frame, strip])


def settled(spec, menagerie):
    model = build_scene(spec, menagerie)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def clip(spec, relation, menagerie, file):
    """Write a clip of about nine seconds of the scripted arm doing the task in this scene: (stage 4 checks, frames written)."""
    model = build_scene(spec, menagerie)
    renderer, cam, frames = mujoco.Renderer(model, HEIGHT, WIDTH), camera(), []

    def grab(m, d):
        renderer.update_scene(d, cam)
        frames.append(renderer.render().copy())

    checks, _ = run_controller(model, spec, relation, on_frame=grab)
    renderer.close()
    step = max(1, round(len(frames) / (CLIP_FPS * 9)))
    writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), CLIP_FPS, (WIDTH, HEIGHT))
    for frame in frames[::step]:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    return checks, len(frames[::step])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    menagerie, out = Path(args.menagerie), Path(args.out)
    (out / "pictures").mkdir(parents=True, exist_ok=True)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    rows = {name: {r["id"]: r for r in json.loads((RESULTS / f"dev_v0_strict3_{name}_greedy.json").read_text())["results"]} for name in ("gemma_sft_v3", "gemma_base")}
    order = sorted(rows["gemma_sft_v3"], key=lambda k: hashlib.sha256(f"media_v0:{k}".encode()).hexdigest())
    chosen, index = [], []
    for group in GROUPS:
        taken = 0
        for key in order:
            v3, base = rows["gemma_sft_v3"][key], rows["gemma_base"][key]
            if v3["group"] != group or taken == 4:
                continue
            try:
                specs = [parse_spec(v3["output"]), parse_spec(base["output"])]
            except SpecError:
                continue
            taken += 1
            chosen.append((key, v3, base, specs))
    for number, (key, v3, base, specs) in enumerate(chosen, 1):
        verdict = lambda r: "passes stages 1-3" if r["passed"] else "fails: " + ", ".join(WORDS.get(c, c) for c in r["reason"].split(":", 1)[-1].split(","))[:44]      # noqa: E731
        panels = [picture(*settled(spec, menagerie), f"{who}: {verdict(r)}") for spec, who, r in zip(specs, ("tuned v3", "base Gemma"), (v3, base))]
        title = np.full((30, WIDTH * 2 + 8, 3), 255, np.uint8)
        cv2.putText(title, v3["text"][:110], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        image = np.vstack([title, np.hstack([panels[0], np.full((panels[0].shape[0], 8, 3), 255, np.uint8), panels[1]])])
        name = f"{number:02d}_{v3['group']}_{key}.png"
        cv2.imwrite(str(out / "pictures" / name), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        index.append(dict(file=f"pictures/{name}", id=key, group=v3["group"], text=v3["text"], v3_passed=bool(v3["passed"]), v3_stage4=v3["stage4"], base_passed=bool(base["passed"]), base_reason=base["reason"]))
    clips, used = [], set()
    candidates = [c for c in chosen if c[1]["stage4"] is True]
    picks = [next((c for c in candidates if c[1]["group"] == g), None) for g in GROUPS]
    picks = [c for c in picks if c] + [c for c in candidates if c not in picks]
    for key, v3, _, specs in picks[:4]:
        name = f"clips/{v3['group']}_{key}.mp4"
        checks, frames = clip(specs[0], next(t for t in TASKS if t["id"] == key)["contract"]["relation"], menagerie, out / name)
        clips.append(dict(file=name, id=key, group=v3["group"], text=v3["text"], stage4_checks=checks, frames=frames))
    (out / "index.json").write_text(json.dumps(dict(rule="see scenespec/analysis/media.py", pictures=index, clips=clips), indent=1) + "\n")
    print(json.dumps(dict(pictures=len(index), clips=[(c["file"], all(c["stage4_checks"].values())) for c in clips])))


TASKS = [json.loads(line) for line in (DATA / "dev_v0.jsonl").read_text().splitlines() if line.strip()]

if __name__ == "__main__":
    main()
