"""Video v10: v9 made understandable without a voiceover. An explainer of what the model does, section cards, fewer
labels per scene, slower failure scenes. Every scene is a saved output of the model named on screen (shots_v8.json).

    python -m scenespec.video.v10 clip --clip h1 --out <folder> [--tiles <folder>[:<override folder>]] [--scale 0.5] [--version 11 --shots shots_v11.json]
Version 11: library shapes only in their resting pose and only of the same kind of object, one variant per object on
both sides of a shot (chosen from the entry's box), else the plain box; the montage redrawn by the same rule (m9).
Clips: h1 hook, ex2 explainer, k_one / k_before / k_after cards, pr4 problem, f6 fix, pf7 proof, of8 where it still
fails, g9 gallery (colour reel and multi-object scene), loop. The one take, failure bar, real next to sim pair,
6,000 montage and end card are reused from v7, v8 and v0.
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scenespec.video import library_hook, stage, v7, v8
from scenespec.video.make import Sink, use_library
from scenespec.video.stage import FPS, H, REC_DT, W
from scenespec.video.v4 import CROSS, FAIL_RGB, PASS_RGB, SHAPE_NOTE, TICK, note, pick_camera, tile_rows
from scenespec.video.v7 import AFTER, ASSETS, BADGES, BEFORE, badge_row, box, card, checks_of, font, hold, overlay, sim_frames, sizes_ref, speed_of
from scenespec.video.v8 import CHOSEN, arm_fails, said, scene_of, start_gap

HERE = Path(__file__).parent
STEPS = (("1  A task sentence", "“put the fork inside the red bowl”"), ("2  Gemma writes the scene", "object size, container size, positions"),
         ("3  A physics simulator builds it", "MuJoCo"), ("4  A scripted arm tries the task", "the model never moves the arm"))
REEL = 6
version = {"n": 10}          # set by --version


def pin_task(r):
    """Version 11: one library variant for this task's object on both sides, from the entry's box (or the plain box)."""
    library_hook.pinned.clear()
    if version["n"] >= 11:
        library_hook.pin(r["task"]["contract"]["object"], json.loads(r["spec"])["object"]["size_m"], [json.loads(r["base_spec"])["object"]["size_m"]])


def unpin():
    library_hook.pinned.clear()


def across(r, who):
    return r[f"{who}_footprint_m"], r[f"{who}_opening_m"]


def fit_before_line(r):
    foot, opening = across(r, "base")
    return f"{r['task']['object_name']}: {foot:.2f} m across  |  {r['task']['target_name']} opening: {opening:.2f} m"


def fit_pair_line(r):
    (bf, bo), (ef, eo) = across(r, "base"), across(r, "entry")
    spec = json.loads(r["spec"])["object"]["size_m"]
    upright = "  (stood upright)" if spec[2] == max(spec) and spec[2] > max(spec[0], spec[1]) else ""
    return f"{r['task']['object_name']} across: before {bf:.2f} m, after {ef:.2f} m{upright}  |  {r['task']['target_name']} opening: before {bo:.2f} m, after {eo:.2f} m"


def goal_line(r, who):
    from scenespec.spec import parse_spec      # noqa: PLC0415

    gap = start_gap(parse_spec(r["base_spec" if who == "base" else "spec"]))
    return f"starts {-gap:.2f} m inside the {r['task']['target_name']}" if gap < 0 else f"starts {gap:.2f} m away from the {r['task']['target_name']}"


def shape_note(frame, s, above=225):
    """The library caption once, at the right, `above` pixels (at full scale) over the bottom edge."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    box(draw, (image.width - 30 * s, image.height - above * s), SHAPE_NOTE, 22 * s, fg=(220, 222, 226), pad=7 * s, right=True)
    return np.asarray(image)


def before_view(sink, r, seconds, s, picked, line, result_text=None, recorded=None, reject=True):
    """One base answer on the full screen: the arm trying, the first failed check in plain words, one number line."""
    scene, states, arm = recorded or scene_of(r["base_spec"], r["task"], False)
    results = checks_of(r["base_spec"], r["task"], sizes_ref(), arm, os.environ["SCENESPEC_MENAGERIE"])
    check = r["base_reason"].split(":", 1)[1].split(",")[0]
    speed = speed_of(states, seconds)
    for image in sim_frames(scene, states, round(W * s), round(H * s), seconds):
        image = overlay(image, s, side=BEFORE, result=(False, result_text or f"fails: {said(check)}"), badges=results, lines=[line], picked=f"picked: {picked}", reject=reject, speed=speed)
        sink.add(note(stage.caption(image, r["task"]["text"], scale=s), scene, s))
    return dict(task_id=r["id"], sentence=r["task"]["text"], model=BEFORE[1], failed_check=check, shown_as=result_text or f"fails: {said(check)}", badges=dict(zip(BADGES, results)), arm=arm, shapes=scene.shapes,
                arm_failed=[k for k, v in arm.items() if not v], speed=speed, source=r["base_source"], how_picked=picked, line=line)


def clip_h1(sink, shots, s):
    r = shots["hook"]
    pin_task(r)
    recorded, failed = arm_fails(r, False)
    assert failed, "the hook's recorded arm run does not fail"
    return [dict(shot=1, **before_view(sink, r, 5.0, s, "picked as the opening example", fit_before_line(r), recorded=recorded), rule=shots["rules"]["hook"])]


def clip_ex2(sink, shots, s):
    """What the system does: four steps appear one by one, then the four checks."""
    w, h = round(W * s), round(H * s)
    seconds, frames = 10.0, []
    for f in range(round(seconds * FPS)):
        t = f / FPS
        image = Image.new("RGB", (w, h), (18, 20, 24))
        draw = ImageDraw.Draw(image)
        draw.text((90 * s, 70 * s), "How this works", font=font(64 * s, True), fill=(255, 255, 255))
        bw, bh, gap, y0 = 390 * s, 260 * s, 54 * s, 220 * s
        for k, (head, sub) in enumerate(STEPS):
            if t < 0.4 + 1.3 * k:
                continue
            x = 90 * s + k * (bw + gap)
            colour = (26, 115, 232) if k == 1 else (48, 52, 58)
            draw.rounded_rectangle([x, y0, x + bw, y0 + bh], radius=18 * s, fill=colour)
            heads = stage.wrap(draw, head, font(34 * s, True), bw - 40 * s)
            for i, line in enumerate(heads):
                draw.text((x + 22 * s, y0 + 24 * s + i * 44 * s), line, font=font(34 * s, True), fill=(255, 255, 255))
            for i, line in enumerate(stage.wrap(draw, sub, font(28 * s), bw - 40 * s)):
                draw.text((x + 22 * s, y0 + 44 * s + 44 * s * len(heads) + i * 36 * s), line, font=font(28 * s), fill=(232, 234, 237))
            if k:
                ax = x - gap + 8 * s
                draw.polygon([(ax, y0 + bh / 2 - 16 * s), (ax + gap - 16 * s, y0 + bh / 2), (ax, y0 + bh / 2 + 16 * s)], fill=(189, 193, 198))
        if t >= 5.8:
            draw.text((90 * s, 560 * s), "A scene passes only if all four checks pass:", font=font(40 * s, True), fill=(255, 255, 255))
            lit = min(4, int((t - 6.0) / 0.35) + 1)
            badge_row(draw, 90 * s, 630 * s, [True if k < lit else None for k in range(4)], s * 1.3)
        if t >= 7.6:
            draw.text((90 * s, 760 * s), "Fine-tuning: a LoRA adapter on Gemma, trained on scene answers that pass these checks.", font=font(34 * s), fill=(232, 234, 237))
            draw.text((90 * s, 820 * s), "Every scene in this video is a saved answer of the model named on screen.", font=font(30 * s), fill=(189, 193, 198))
        frames.append(np.asarray(image))
    for frame in frames:
        sink.add(frame)
    return [dict(shot=2, part="explainer", model="", text=[f"{a}: {b}" for a, b in STEPS])]


CARDS = dict(k_one=([("One example, start to finish", 60, (255, 255, 255)), ("after fine-tuning, at real speed", 40, (189, 193, 198))], 2.0),
             k_before=([("Before fine-tuning", 64, (255, 255, 255)), ("Gemma 4 26B fails 182 of 257 dev tasks. The worst kind:", 42, (232, 234, 237)),
                        ("the object does not fit the container it wrote.", 42, (232, 234, 237))], 3.0),
             k_after=([("Same sentences, after fine-tuning", 64, (255, 255, 255)), ("Left: before. Right: after.", 44, (189, 193, 198))], 2.5))


def clip_card(sink, name, s):
    lines, seconds = CARDS[name]
    card(sink, lines, seconds, s)
    return [dict(shot=name, model="", text=[line for line, _, _ in lines])]


def raw_answer(sink, r, seconds, s):
    """A base answer that builds no scene: the raw answer, the bad field in red, and why it is refused."""
    image = Image.new("RGB", (round(W * s), round(H * s)), (18, 20, 24))
    draw = ImageDraw.Draw(image)
    y = box(draw, (34 * s, 26 * s), BEFORE[0], 56 * s, bg=BEFORE[2], bold=True, pad=14 * s)
    y = box(draw, (34 * s, y), BEFORE[1], 28 * s, fg=(232, 234, 237), pad=8 * s)
    y = box(draw, (34 * s, y), f"{CROSS} fails: {said('unknown_value')}: no scene is built", 32 * s, bg=FAIL_RGB, bold=True, pad=10 * s)
    badge_row(draw, 34 * s, y, [False, None, None, None], s)
    face = font(30 * s)
    field = re.search(r'"shape":\s*"([^"]*)"', r["raw"])
    yy = 400 * s
    draw.text((100 * s, yy - 60 * s), "Gemma's answer:", font=font(30 * s, True), fill=(189, 193, 198))
    for line in stage.wrap(draw, r["raw"].replace(field.group(0), field.group(0).replace(" ", " ")), face, image.width - 200 * s):
        line = line.replace(" ", " ")
        x = 100 * s
        for k, part in enumerate(line.split(field.group(0)) if field.group(0) in line else [line]):
            if k:
                draw.text((x, yy), field.group(0), font=face, fill=(242, 139, 130))
                draw.line([x, yy + 38 * s, x + draw.textlength(field.group(0), font=face), yy + 38 * s], fill=(242, 139, 130), width=max(2, round(3 * s)))
                x += draw.textlength(field.group(0), font=face)
            draw.text((x, yy), part, font=face, fill=(232, 234, 237))
            x += draw.textlength(part, font=face)
        yy += 46 * s
    draw.text((100 * s, yy + 40 * s), f"“{field.group(1)}” is not an allowed shape (the format allows only “box”), so no scene can be built.", font=font(32 * s), fill=(242, 139, 130))
    frame = stage.caption(np.asarray(image), r["task"]["text"], scale=s)
    for _ in range(round(seconds * FPS)):
        sink.add(frame)
    return dict(task_id=r["id"], sentence=r["task"]["text"], model=BEFORE[1], failed_check="unknown_value", shown_as=f"fails: {said('unknown_value')}: no scene is built", source=r["base_source"],
                how_picked="the first dev task where base's answer builds no scene")


def clip_pr4(sink, shots, s, out):
    rows, t, tried = [], 0.0, []
    picked = f"4 worst fits of {shots['fit_first_failures_total']} (ranked among the {shots['fit_failures']} the entry fixes)"
    if shots.get("fit_pool") is not None:
        picked = f"4 worst fits among {shots['fit_pool']} the entry fixes with the object lying and a wider opening ({shots['fit_first_failures_total']} fit failures in all)"
    for r in shots["worst_fit_candidates"]:
        pin_task(r)
        recorded, failed = arm_fails(r, False)
        tried.append(dict(id=r["id"], recorded_arm_failed=[k for k, v in recorded[2].items() if not v]))
        if not failed:
            continue
        rows.append(dict(shot=4, part="worst fit", start_in_clip=t, ratio=r["ratio"], **before_view(sink, r, 4.0, s, picked, fit_before_line(r), recorded=recorded), rule=shots["rules"]["worst_fit"]))
        t += 4.0
        if len(rows) == 4:
            break
    assert len(rows) == 4, tried
    (Path(out) / CHOSEN).write_text(json.dumps(dict(worst_fit=[r["task_id"] for r in rows], tried=tried), indent=1))
    rows[0]["candidates_tried"] = tried
    g = shots["already_in_goal"]
    pin_task(g)
    rows.append(dict(shot=4, part="already in goal", start_in_clip=t, **before_view(sink, g, 4.0, s, "first failure of this kind in task id order", f"the {g['task']['object_name']} {goal_line(g, 'base')}",
                                                                                  result_text=f"fails: {said('not_in_goal_at_start')}"), rule=shots["rules"]["already_in_goal"]))
    t += 4.0
    rows.append(dict(shot=4, part="broken output", start_in_clip=t, **raw_answer(sink, shots["broken"], 4.0, s)))
    return rows


def clip_f6(sink, shots, s, out):
    rows, men, ref = [], os.environ["SCENESPEC_MENAGERIE"], sizes_ref()
    half = round(W * s) // 2
    fits = v8.chosen_fits(shots, out)
    for r in fits + [shots["already_in_goal"]]:
        fit = r in fits
        pin_task(r)
        (bs, bst, barm), (es, est, earm) = scene_of(r["base_spec"], r["task"], False), scene_of(r["spec"], r["task"], False)
        assert not all(barm.values()), f"{r['id']}: base's recorded arm run passes here"
        bres, eres = checks_of(r["base_spec"], r["task"], ref, barm, men), checks_of(r["spec"], r["task"], ref, earm, men)
        line = fit_pair_line(r) if fit else f"{r['task']['object_name']}: before {goal_line(r, 'base')}, after {goal_line(r, 'entry')}"
        check = said("not_in_goal_at_start") if not fit else said(r["base_reason"].split(":", 1)[1].split(",")[0])
        speed = speed_of(est, 4.0)
        library = any(str(v).startswith("library") for sc in (bs, es) for v in sc.shapes.values())
        for left, right in zip(sim_frames(bs, bst, half, round(H * s), 4.0), sim_frames(es, est, half, round(H * s), 4.0)):
            left = overlay(left, s * 0.75, side=BEFORE, result=(False, f"fails: {check}"), badges=bres, reject=True, speed=speed)
            right = overlay(right, s * 0.75, side=AFTER, result=(True, "passes"), badges=eres, speed=speed)
            frame = np.concatenate([left, right], 1)
            frame[:, half - 2: half + 2] = 255
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            face = font(30 * s)
            box(draw, (round(W * s) / 2 - draw.textlength(line, font=face) / 2 - 12 * s, H * s - 290 * s), line, 30 * s, pad=10 * s)
            frame = np.asarray(image)
            if library:
                frame = shape_note(frame, s)
            sink.add(stage.caption(frame, r["task"]["text"], scale=s))
        rows.append(dict(shot=6, start_in_clip=4.0 * len(rows), task_id=r["id"], sentence=r["task"]["text"], number_line=line, shapes_before=bs.shapes, shapes_after=es.shapes, model=f"left: {BEFORE[1]}, right: {AFTER[1]} (donor vote)",
                         badges_before=dict(zip(BADGES, bres)), badges_after=dict(zip(BADGES, eres)), arm_after=earm, source=f"{r['base_source']}; {r['source']}", speed=speed))
    return rows


def clip_pf7(sink, shots, s, tiles_folder):
    rows, t = [], 0.0
    for info in v7.wall(sink, shots, s, tiles_folder, tile_rows(shots), (4.0, 2.5, 2.5), legend="each tile is one task; green = passes all four checks"):
        rows.append(dict(shot=7, part="wall", start_in_clip=t, model=f"left: {BEFORE[1]}, right: {AFTER[1]}", **info, rule="every task"))
        t += info["seconds"]
    hold(sink, ASSETS / "fresh_bar_v10.png", 3.0, s)
    rows.append(dict(shot=7, part="1,000 fresh items", start_in_clip=t, numbers={"before fine-tuning": 156, "after fine-tuning": 690, "gpt-6.2-sol few-shot": 677, "grok-4.7 few-shot": 567}))
    return rows


def clip_of8(sink, shots, s):
    unpin()
    rows, men, ref = [], os.environ["SCENESPEC_MENAGERIE"], sizes_ref()
    for r in shots["ours"]:
        scene, states, arm = scene_of(r["spec"], r["task"], False)
        results = checks_of(r["spec"], r["task"], ref, arm, men)
        speed = speed_of(states, 3.0)
        for image in sim_frames(scene, states, round(W * s), round(H * s), 3.0):
            image = overlay(image, s, side=AFTER, result=(False, f"still fails after fine-tuning: {said(r['failed_check'])}"), badges=results,
                            picked="picked: first 2 dev failures of ours, one per check", reject=True, speed=speed)
            sink.add(note(stage.caption(image, r["task"]["text"], scale=s), scene, s))
        rows.append(dict(shot=8, start_in_clip=3.0 * len(rows), task_id=r["id"], sentence=r["task"]["text"], model=AFTER[1] + " (donor vote)", failed_check=r["failed_check"], badges=dict(zip(BADGES, results)),
                         arm=arm, speed=speed, source=r["source"]))
    return rows


def header(frame, text, s):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    face = font(40 * s, True)
    box(draw, (image.width - 30 * s, 26 * s), text, 40 * s, pad=14 * s, right=True)
    return np.asarray(image)


def clip_g9(sink, shots, s):
    """More scenes from the fine-tuned model: the first 6 colour reel scenes whose recorded run passes every check, then
    the multi-object scene, under one header."""
    from scenespec.multi.spec import parse_spec as parse_multi      # noqa: PLC0415
    from scenespec.spec import parse_spec      # noqa: PLC0415

    unpin()
    v4 = json.loads((HERE / "shots_v4.json").read_text())
    w, h = round(W * s), round(H * s)
    rows, men, ref, title = [], os.environ["SCENESPEC_MENAGERIE"], sizes_ref(), "More scenes written by the fine-tuned model"
    for c in v4["shot3"]:
        size = json.loads(c["spec"])["object"]["size_m"]
        if version["n"] >= 11 and size[2] != min(size):          # version 11: only objects lying down (a toothbrush stood on its end looks wrong even as an upright shape)
            continue
        scene = stage.Scene(parse_spec(c["spec"]), c["task"], men)
        if version["n"] >= 11 and not scene.shapes:
            continue
        states, arm = scene.attempt()
        results = checks_of(c["spec"], c["task"], ref, arm, men)
        if not all(results):
            continue
        player = stage.Player(scene, w, h)
        for f in range(FPS):
            share = 0.30 + 0.50 * f / FPS
            distance, look = pick_camera(scene, share)
            image = player.frame(states[min(len(states) - 1, int(share * (len(states) - 1)))], 146, distance=distance, lookat=look)
            image = overlay(image, s, side=AFTER, badges=results, speed=f"{0.5 * len(states) * REC_DT:.1f}x speed")
            sink.add(header(note(stage.caption(image, c["task"]["text"], scale=s), scene, s), title, s))
        player.close()
        rows.append(dict(shot=9, part="colour reel", start_in_clip=float(len(rows)), task_id=c["id"], sentence=c["task"]["text"], model=AFTER[1] + " (donor vote)", shapes=scene.shapes, badges=dict(zip(BADGES, results)), arm=arm))
        if len(rows) == REEL:
            break
    os.environ["VIDEO_LIBRARY_STRICT"] = "1"
    for c in v4["shot5_candidates"]:
        scene = stage.Scene(parse_multi(c["spec"]), c["task"], men, multi=True)
        states, arm = scene.attempt()
        if all(arm.values()):
            break
    else:
        raise RuntimeError("no multi-object candidate's recorded run passes every arm check")
    player = stage.Player(scene, w, h)
    seconds = 2.5
    for f in range(round(seconds * FPS)):
        share = 0.25 + 0.6 * f / (seconds * FPS)
        image = player.frame(states[min(len(states) - 1, int(share * (len(states) - 1)))], 148, distance=1.0)
        image = overlay(image, s, side=AFTER, result=(True, "three objects; the arm moves the one the sentence names"), speed=f"{0.6 * len(states) * REC_DT / seconds:.1f}x speed")
        image = stage.caption(image, c["task"]["text"], scale=s)
        if any(str(v).startswith("library") for v in scene.shapes.values()):
            image = shape_note(image, s, above=250)
        sink.add(header(image, title, s))
    player.close()
    rows.append(dict(shot=9, part="multi-object", start_in_clip=float(REEL), task_id=c["id"], sentence=c["task"]["text"], model=AFTER[1] + " (multi-object format)", shapes=scene.shapes, arm=arm))
    return rows


def clip_m9(sink, shots, s):
    """The scale run's grid (the 24 scenes of the v0 montage, shots_v0.json) redrawn under the shape rule, held 1.5 s."""
    from scenespec.spec import parse_spec      # noqa: PLC0415

    unpin()
    c = json.loads((HERE / "shots_v0.json").read_text())["clips"]["shot4"]
    cols, rows_n = 6, 4
    w, h = round(W * s), round(H * s)
    tw, th = w // cols, h // rows_n
    grid = np.zeros((h, w, 3), np.uint8)
    rows = []
    for i, sc in enumerate(c["scenes"][: cols * rows_n]):
        scene = stage.Scene(parse_spec(sc["spec"]), sc["task"], os.environ["SCENESPEC_MENAGERIE"])
        player = stage.Player(scene, tw, th)
        tile = Image.fromarray(player.frame(scene.settle(0.05)[0], 150, distance=1.3))
        player.close()
        draw = ImageDraw.Draw(tile)
        draw.rectangle([0, th - 26 * s, tw, th], fill=(40, 42, 46))
        draw.text((6 * s, th - 23 * s), sc["task"]["text"][:48], font=font(17 * s), fill=(232, 234, 237))
        grid[(i // cols) * th: (i // cols + 1) * th, (i % cols) * tw: (i % cols + 1) * tw] = np.asarray(tile)
        rows.append(dict(task_id=sc["id"], sentence=sc["task"]["text"], shapes=scene.shapes))
    image = Image.fromarray(grid)
    draw = ImageDraw.Draw(image)
    y = 30 * s
    for text in ("6,000 scenes", "5,826 pass every check (97 percent)", "Gemma 4 26B + earlier adapter (v11), scale run"):
        y = box(draw, (40 * s, y), text, 44 * s, bold=True, pad=14 * s)
    frame = np.asarray(image)
    if any(str(v).startswith("library") for r in rows for v in r["shapes"].values()):
        frame = shape_note(frame, s, above=60)
    for _ in range(round(1.5 * FPS)):
        sink.add(frame)
    return [dict(shot=9, part="6,000 scenes", model="Gemma 4 26B + earlier adapter (v11), fast donors (scale run)", scenes=rows, source=c["source"])]


def pin_tile(r):
    """Version 11 wall tiles: each object keeps one variant on both sides of the wall, chosen from the entry's box."""
    library_hook.pinned.clear()
    try:
        mine, entry = json.loads(r["text"]), json.loads(r["entry"])
    except (TypeError, ValueError):
        return
    if not isinstance(mine, dict) or not isinstance(entry, dict):
        return
    if r["multi"]:
        sizes = lambda d: {o.get("name"): o.get("size_m") for o in d.get("objects", []) if isinstance(o, dict)}      # noqa: E731
        theirs, ours = sizes(mine), sizes(entry)
        pairs = [(name, ours.get(name) or box, box) for name, box in theirs.items()]
    else:
        pairs = [(r["task"]["contract"]["object"], (entry.get("object") or {}).get("size_m"), (mine.get("object") or {}).get("size_m"))]
    for name, entry_box, box in pairs:
        if isinstance(entry_box, list) and isinstance(box, list) and len(entry_box) == len(box) == 3:
            library_hook.pin(name, entry_box, [box])


def render_tiles(rows, out):
    """Version 11 wall tiles: {key: small still}, the same view as v4's tiles, shapes by the version 11 rule."""
    from scenespec.multi.spec import parse_spec as parse_multi      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415
    from scenespec.video.make import close_lookat      # noqa: PLC0415
    from scenespec.video.v4 import TILE      # noqa: PLC0415

    men, tiles = os.environ["SCENESPEC_MENAGERIE"], {}
    for r in rows:
        try:
            spec = (parse_multi if r["multi"] else parse_spec)(r["text"])
        except (SpecError, ValueError, KeyError, TypeError):
            continue
        pin_tile(r)
        try:
            scene = stage.Scene(spec, r["task"], men, multi=r["multi"])
            player = stage.Player(scene, *TILE)
            tiles[r["key"]] = player.frame(scene.settle(0.05)[0], 146, distance=1.0 if r["multi"] else 0.62, lookat=None if r["multi"] else close_lookat(scene, 0.0))
            player.close()
        except Exception:      # noqa: BLE001 - a scene the compiler refuses: no tile
            continue
    np.savez_compressed(out, **tiles)
    return len(tiles)


def clip_loop(out, shots):
    """10 s for social posts, 1280 x 720: the hook's base answer beside its fixed version, crossfaded so it loops."""
    r = shots["hook"]
    pin_task(r)
    w, h, s = 1280, 720, 1280 / W
    (bs, bst, barm), (es, est, _) = scene_of(r["base_spec"], r["task"], False), scene_of(r["spec"], r["task"], False)
    assert not all(barm.values()), "the hook's recorded arm run does not fail"
    seconds, fade = 10.0, 15
    line, check = fit_pair_line(r), said(r["base_reason"].split(":", 1)[1].split(",")[0])
    frames = []
    for left, right in zip(sim_frames(bs, bst, w // 2, h, seconds + fade / FPS), sim_frames(es, est, w // 2, h, seconds + fade / FPS)):
        left = overlay(left, s * 0.8, side=BEFORE, result=(False, f"fails: {check}"), speed=speed_of(bst, seconds))
        right = overlay(right, s * 0.8, side=AFTER, result=(True, "passes"), speed=speed_of(est, seconds))
        frame = np.concatenate([left, right], 1)
        frame[:, w // 2 - 1: w // 2 + 1] = 255
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        box(draw, (w / 2 - draw.textlength(line, font=font(18)) / 2 - 8, h - 175), line, 18, pad=8)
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
    ap.add_argument("step", choices=("clip", "tiles"))
    ap.add_argument("--clip", default="")
    ap.add_argument("--rows", default="")
    ap.add_argument("--shots", default=str(HERE / "shots_v8.json"))
    ap.add_argument("--tiles", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--version", type=int, default=10, choices=(10, 11))
    args = ap.parse_args()
    version["n"] = args.version
    if args.version >= 11:
        os.environ.update(VIDEO_NATURAL="1", VIDEO_LIBRARY_STRICT="1")
    use_library()
    if args.step == "tiles":
        print(json.dumps(dict(tiles=render_tiles(json.loads(Path(args.rows).read_text()), args.out))))
        return
    v8.style.update(plate=False, plain=True)
    shots = json.loads(Path(args.shots).read_text())
    v7.SHOTS.update(shots)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.clip == "loop":
        info, rows = clip_loop(out, shots)
    else:
        sink = Sink(out / f"{args.clip}.mp4", round(W * args.scale) // 2 * 2, round(H * args.scale))
        work = dict(h1=lambda: clip_h1(sink, shots, args.scale), ex2=lambda: clip_ex2(sink, shots, args.scale), pr4=lambda: clip_pr4(sink, shots, args.scale, out),
                    f6=lambda: clip_f6(sink, shots, args.scale, out), pf7=lambda: clip_pf7(sink, shots, args.scale, args.tiles), of8=lambda: clip_of8(sink, shots, args.scale),
                    g9=lambda: clip_g9(sink, shots, args.scale), m9=lambda: clip_m9(sink, shots, args.scale), **{k: (lambda k=k: clip_card(sink, k, args.scale)) for k in CARDS})
        rows = work[args.clip]()
        info = sink.close()
    (out / f"{args.clip}.json").write_text(json.dumps(dict(clip=args.clip, **info, rows=rows), indent=1) + "\n")
    print(json.dumps(dict(clip=args.clip, **info, rows=len(rows))))


if __name__ == "__main__":
    main()
