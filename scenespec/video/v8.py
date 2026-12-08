"""Video v8: the story told through fit failures. Every scene is a saved output of the model named on screen
(shots_v8.json). Helpers, labels and the walls come from v7.

    python -m scenespec.video.v8 clip --clip h1 --out <folder> [--tiles <folder>] [--scale 0.5] [--version 9]
Version 9: no footprint plate, and failed checks in plain words (the failure bar's wording).
Clips: h1 hook, pr3 problem, bar4 failure bar, f5 fix, pf7 proof, of8 where it still fails, loop (10 s, 1280 x 720).
The title card, the one take, the real next to sim pair and the end card are v7's clips; the colour reel, the
multi-object scene and the 6,000 montage are cut from v6 and v0 when the video is assembled.
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scenespec.video import stage, v7
from scenespec.video.make import Sink, use_library
from scenespec.video.stage import FPS, H, W
from scenespec.video.v4 import note, tile_rows
from scenespec.video.v7 import AFTER, ASSETS, BADGES, BEFORE, box, card, checks_of, font, hold, overlay, sim_frames, sizes_ref, speed_of

HERE = Path(__file__).parent
PLATE_NOTE = "faint plate: the object's footprint, over the target's opening"
GOAL_NOTE = "object starts in the goal"
PLAIN = {"object_fits_target": "object doesn't fit the target", "target_size_plausible": "target wrong size", "not_in_goal_at_start": "object already in the goal",
         "object_size_plausible": "object wrong size", "unknown_value": "not a valid output", "kind_matches_relation": "wrong kind of target"}          # the failure bar's wording
style = {"plate": True, "plain": False}          # set by --version


def said(check):
    """A failed check as shown on screen: its code name in v8, plain words in v9."""
    return PLAIN.get(check, check) if style["plain"] else check


def fit_lines(r):
    return [fit_line(r, r["task"])] + ([PLATE_NOTE] if style["plate"] else [])


def plate(spec):
    """A faint flat box the size of the object's footprint (its extents at its yaw), at the target's rim, centred on it."""
    o, t = spec.object, spec.target
    c, s = abs(math.cos(o.yaw_rad)), abs(math.sin(o.yaw_rad))
    fx, fy = o.size_m[0] * c + o.size_m[1] * s, o.size_m[0] * s + o.size_m[1] * c
    return [([fx, fy, 0.003], t.xy_m, 0.45, t.height_m + 0.004)]


def scene_of(spec_text, task, with_plate):
    from scenespec.spec import parse_spec      # noqa: PLC0415

    spec = parse_spec(spec_text)
    scene = stage.Scene(spec, task, os.environ["SCENESPEC_MENAGERIE"], ghosts=plate(spec) if with_plate and style["plate"] else ())
    states, arm = scene.attempt()
    return scene, states, arm


def start_gap(spec):
    """The checker's start gap: metres between the object's footprint and the target's at the start (negative: inside)."""
    o, t = spec.object, spec.target
    reach = math.hypot(o.size_m[0], o.size_m[1]) / 2
    outer = t.half_m + (0.006 if t.kind == "container" else 0.0)
    return math.dist(o.xy_m, t.xy_m) - reach - outer * (math.sqrt(2) if t.footprint == "square" else 1.0)


def fit_line(r, task):
    name, target = task["object_name"], task["target_name"]
    return f"{name} footprint before {r['base_footprint_m']:.2f} m, after {r['entry_footprint_m']:.2f} m; {target} opening before {r['base_opening_m']:.2f} m, after {r['entry_opening_m']:.2f} m"


def goal_line(r):
    from scenespec.spec import parse_spec      # noqa: PLC0415

    b, e = start_gap(parse_spec(r["base_spec"])), start_gap(parse_spec(r["spec"]))
    return f"gap to the {r['task']['target_name']} at the start: before {b:.2f} m, after {e:.2f} m (the checker needs 0.02 m)"


CHOSEN = "chosen_v8.json"


def arm_fails(r, with_plate=True):
    """(scene, states, arm) of base's answer, and whether the recorded run fails at least one arm check."""
    scene, states, arm = scene_of(r["base_spec"], r["task"], with_plate)
    return (scene, states, arm), not all(arm.values())


def chosen_fits(shots, out):
    """The 4 worst fits as chosen by the problem clip from the recorded runs (written there, read by the fix clip)."""
    ids = json.loads((Path(out) / CHOSEN).read_text())["worst_fit"]
    return [next(r for r in shots["worst_fit_candidates"] if r["id"] == k) for k in ids]


def before_view(sink, r, seconds, s, picked, lines, with_plate, result_text=None, recorded=None):
    """One base answer on the full screen: the arm trying, the first failed check in red."""
    scene, states, arm = recorded or scene_of(r["base_spec"], r["task"], with_plate)
    results = checks_of(r["base_spec"], r["task"], sizes_ref(), arm, os.environ["SCENESPEC_MENAGERIE"])
    check = r["base_reason"].split(":", 1)[1].split(",")[0]
    speed = speed_of(states, seconds)
    for image in sim_frames(scene, states, round(W * s), round(H * s), seconds):
        image = overlay(image, s, side=BEFORE, result=(False, result_text or f"fails: {said(check)}"), badges=results, lines=lines, picked=picked, reject=True, speed=speed)
        sink.add(note(stage.caption(image, r["task"]["text"], scale=s), scene, s))
    return dict(task_id=r["id"], sentence=r["task"]["text"], model=BEFORE[1], failed_check=check, badges=dict(zip(BADGES, results)), arm=arm,
                arm_failed=[k for k, v in arm.items() if not v], speed=speed, source=r["base_source"], how_picked=picked, lines=lines)


def picked_fit(shots):
    return f"picked: 4 worst fits of {shots['fit_first_failures_total']} (ranked among the {shots['fit_failures']} the entry fixes)"


def clip_h1(sink, shots, s):
    r = shots["hook"]
    recorded, failed = arm_fails(r)
    assert failed, "the hook's recorded arm run does not fail"
    picked = picked_fit(shots) if shots["hook_in_worst"] else "picked as the opening example"
    return [dict(shot=1, **before_view(sink, r, 5.0, s, picked, fit_lines(r), True, recorded=recorded), rule=shots["rules"]["hook"])]


def clip_pr3(sink, shots, s, out):
    rows, t, tried = [], 0.0, []
    for r in shots["worst_fit_candidates"]:
        recorded, failed = arm_fails(r)
        tried.append(dict(id=r["id"], recorded_arm_failed=[k for k, v in recorded[2].items() if not v]))
        if not failed:
            continue
        rows.append(dict(shot=3, part="worst fit", start_in_clip=t, ratio=r["ratio"], **before_view(sink, r, 3.0, s, picked_fit(shots), fit_lines(r), True, recorded=recorded),
                         rule=shots["rules"]["worst_fit"]))
        t += 3.0
        if len(rows) == 4:
            break
    assert len(rows) == 4, tried
    (Path(out) / CHOSEN).write_text(json.dumps(dict(worst_fit=[r["task_id"] for r in rows], tried=tried), indent=1))
    rows[0]["candidates_tried"] = tried
    g = shots["already_in_goal"]
    rows.append(dict(shot=3, part="already in goal", start_in_clip=t, **before_view(sink, g, 3.0, s, "picked: first base failure of this kind in task id order", [goal_line(g)], False, result_text=f"fails: {said('not_in_goal_at_start') if style['plain'] else GOAL_NOTE}"),
                     rule=shots["rules"]["already_in_goal"]))
    t += 3.0
    rows.append(dict(shot=3, part="broken output", start_in_clip=t, **v7.raw_answer(sink, shots["broken"], 2.5, s, label=said("unknown_value") if style["plain"] else None)))
    return rows


def clip_bar4(sink, shots, s):
    hold(sink, ASSETS / "failure_bar_v8.png", 6.0, s)
    return [dict(shot=4, part="failure bar", model=BEFORE[1], numbers=shots["failure_bar"], vo_gap=[0.0, 6.0])]


def clip_f5(sink, shots, s, out):
    rows, men, ref = [], os.environ["SCENESPEC_MENAGERIE"], sizes_ref()
    half = round(W * s) // 2
    fits = chosen_fits(shots, out)
    for r in fits + [shots["already_in_goal"]]:
        fit = r in fits
        (bs, bst, barm), (es, est, earm) = scene_of(r["base_spec"], r["task"], fit), scene_of(r["spec"], r["task"], fit)
        assert not all(barm.values()), f"{r['id']}: base's recorded arm run passes here"
        bres, eres = checks_of(r["base_spec"], r["task"], ref, barm, men), checks_of(r["spec"], r["task"], ref, earm, men)
        line = fit_line(r, r["task"]) if fit else goal_line(r)
        check = (said("not_in_goal_at_start") if style["plain"] else GOAL_NOTE) if not fit else said(r["base_reason"].split(":", 1)[1].split(",")[0])
        speed = speed_of(est, 3.0)
        for left, right in zip(sim_frames(bs, bst, half, round(H * s), 3.0), sim_frames(es, est, half, round(H * s), 3.0)):
            left = note(overlay(left, s * 0.62, side=BEFORE, result=(False, f"fails: {check}"), badges=bres, reject=True, speed=speed), bs, s * 0.62)
            right = note(overlay(right, s * 0.62, side=AFTER, result=(True, "passes"), badges=eres, speed=speed), es, s * 0.62)
            frame = np.concatenate([left, right], 1)
            frame[:, half - 2: half + 2] = 255
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            face = font(28 * s)
            box(draw, (round(W * s) / 2 - draw.textlength(line, font=face) / 2 - 12 * s, H * s - 280 * s), line, 28 * s, pad=10 * s)
            sink.add(stage.caption(np.asarray(image), r["task"]["text"], scale=s))
        rows.append(dict(shot=5, start_in_clip=3.0 * len(rows), task_id=r["id"], sentence=r["task"]["text"], number_line=line, model=f"left: {BEFORE[1]}, right: {AFTER[1]} (donor vote)",
                         badges_before=dict(zip(BADGES, bres)), badges_after=dict(zip(BADGES, eres)), arm_after=earm, source=f"{r['base_source']}; {r['source']}", speed=speed,
                         how_picked="the 4 worst fits and the already-in-goal case of shot 3"))
    return rows


def clip_pf7(sink, shots, s, tiles_folder):
    card(sink, [("Passes = valid output, sizes in range,", 54, (255, 255, 255)), ("scene builds and settles, arm picks and places it.", 54, (255, 255, 255))], 2.5, s)
    rows = [dict(shot=7, part="definition", start_in_clip=0.0, vo_gap=[0.0, 2.5])]
    t = 2.5
    for info in v7.wall(sink, shots, s, tiles_folder, tile_rows(shots), (3.5, 2.0, 2.0)):
        rows.append(dict(shot=7, part="wall", start_in_clip=t, model=f"left: {BEFORE[1]}, right: {AFTER[1]}", **info, rule="every task"))
        t += info["seconds"]
    hold(sink, ASSETS / "fresh_bar.png", 2.0, s)
    rows.append(dict(shot=7, part="1,000 fresh items", start_in_clip=t, numbers={"before fine-tuning": 156, "after fine-tuning": 690, "gpt-6.2-sol few-shot": 677, "grok-4.7 few-shot": 567}))
    return rows


def clip_of8(sink, shots, s):
    rows, men, ref = [], os.environ["SCENESPEC_MENAGERIE"], sizes_ref()
    for r in shots["ours"]:
        scene, states, arm = scene_of(r["spec"], r["task"], False)
        results = checks_of(r["spec"], r["task"], ref, arm, men)
        speed = speed_of(states, 3.0)
        for image in sim_frames(scene, states, round(W * s), round(H * s), 3.0):
            image = overlay(image, s, side=AFTER, result=(False, f"after fine-tuning: still fails: {said(r['failed_check'])}"), badges=results, picked="picked: first 2 dev failures of ours, one per check", reject=True, speed=speed)
            sink.add(note(stage.caption(image, r["task"]["text"], scale=s), scene, s))
        rows.append(dict(shot=8, start_in_clip=3.0 * len(rows), task_id=r["id"], sentence=r["task"]["text"], model=AFTER[1] + " (donor vote)", failed_check=r["failed_check"], badges=dict(zip(BADGES, results)),
                         arm=arm, speed=speed, source=r["source"]))
    return rows


def clip_loop(out, shots):
    """10 s for social posts, 1280 x 720: the hook's base answer beside its fixed version, crossfaded so it loops."""
    r = shots["hook"]
    w, h, s = 1280, 720, 1280 / W
    (bs, bst, barm), (es, est, _) = scene_of(r["base_spec"], r["task"], True), scene_of(r["spec"], r["task"], True)
    assert not all(barm.values()), "the hook's recorded arm run does not fail"
    seconds, fade = 10.0, 15
    line, check = fit_line(r, r["task"]), said(r["base_reason"].split(":", 1)[1].split(",")[0])
    frames = []
    for left, right in zip(sim_frames(bs, bst, w // 2, h, seconds + fade / FPS), sim_frames(es, est, w // 2, h, seconds + fade / FPS)):
        left = overlay(left, s * 0.7, side=BEFORE, result=(False, f"fails: {check}"), reject=True, speed=speed_of(bst, seconds))
        right = overlay(right, s * 0.7, side=AFTER, result=(True, "passes"), speed=speed_of(est, seconds))
        frame = np.concatenate([left, right], 1)
        frame[:, w // 2 - 1: w // 2 + 1] = 255
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        box(draw, (w / 2 - draw.textlength(line, font=font(18)) / 2 - 8, h - 170), line, 18, pad=8)
        frames.append(stage.caption(np.asarray(image), r["task"]["text"], scale=s))
    n = round(seconds * FPS)
    sink = Sink(Path(out) / "loop.mp4", w, h)
    for i in range(n):
        frame = frames[i]
        if i < fade:          # the start fades in from the frames after the end, so the last frame runs into the first
            a = i / fade
            frame = (a * frame + (1 - a) * frames[n + i]).astype(np.uint8)
        sink.add(frame)
    return sink.close(), [dict(shot="loop", task_id=r["id"], sentence=r["task"]["text"], number_line=line, model=f"left: {BEFORE[1]}, right: {AFTER[1]}")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("clip",))
    ap.add_argument("--clip", required=True)
    ap.add_argument("--shots", default=str(HERE / "shots_v8.json"))
    ap.add_argument("--tiles", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--version", type=int, default=8, choices=(8, 9))
    args = ap.parse_args()
    style.update(plate=args.version == 8, plain=args.version == 9)
    use_library()
    shots = json.loads(Path(args.shots).read_text())
    v7.SHOTS.update(shots)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.clip == "loop":
        info, rows = clip_loop(out, shots)
    else:
        sink = Sink(out / f"{args.clip}.mp4", round(W * args.scale) // 2 * 2, round(H * args.scale))
        work = dict(h1=lambda: clip_h1(sink, shots, args.scale), pr3=lambda: clip_pr3(sink, shots, args.scale, out), bar4=lambda: clip_bar4(sink, shots, args.scale),
                    f5=lambda: clip_f5(sink, shots, args.scale, out), pf7=lambda: clip_pf7(sink, shots, args.scale, args.tiles), of8=lambda: clip_of8(sink, shots, args.scale))
        rows = work[args.clip]()
        info = sink.close()
    (out / f"{args.clip}.json").write_text(json.dumps(dict(clip=args.clip, **info, rows=rows), indent=1) + "\n")
    print(json.dumps(dict(clip=args.clip, **info, rows=len(rows))))


if __name__ == "__main__":
    main()
