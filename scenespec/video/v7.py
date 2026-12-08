"""Video v7: why fine-tuning is needed. Every scene is a saved output of the model named on screen (shots_v7.json).

    python -m scenespec.video.v7 clip --clip h1 --out <folder> [--tiles <folder>] [--scale 0.5]
Clips: h1 hook, t2 title, pr3 problem, w4 why (size chart), f5 fix, o6 one take, pf7 proof, of8 where it still fails,
r9 real next to sim, e10 end card, loop (10 s for social posts, 1280 x 720). The rest of shot 9 is cut from v6 clips
when the video is assembled.
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scenespec.video import stage
from scenespec.video.make import Sink, close_lookat, use_library
from scenespec.video.stage import FPS, H, REC_DT, W
from scenespec.video.v4 import CROSS, FAIL_RGB, PASS_RGB, TICK, fields, note, panel, pick_camera, tile_rows

HERE = Path(__file__).parent
ASSETS = HERE / "v7_assets"
BEFORE, AFTER = ("Before fine-tuning", "Gemma 4 26B", (95, 99, 104)), ("After fine-tuning", "Gemma 4 26B + our LoRA", (26, 115, 232))
SIM_NOTE = "simulation; arm moved by a scripted controller"
REJECT_NOTE = "checker rejects this answer; run shown to illustrate"
BADGES = ("valid output", "sizes in range", "scene settles", "arm places it")


def font(size, bold=False):
    return stage.font(max(8, round(size)), bold=bold)


def box(draw, xy, text, size, fg=(255, 255, 255), bg=(16, 18, 22), bold=False, right=False, pad=12):
    face = font(size, bold)
    w = draw.textlength(text, font=face)
    x, y = xy
    if right:
        x = x - w - 2 * pad
    draw.rounded_rectangle([x, y, x + w + 2 * pad, y + size * 1.35 + pad], radius=pad, fill=bg)
    draw.text((x + pad, y + pad * 0.5), text, font=face, fill=fg)
    return y + size * 1.35 + pad + 8


def badge_row(draw, x, y, results, s):
    """The four checks; True a green tick, False a red cross, None grey (not run)."""
    face = font(26 * s, bold=True)
    for name, ok in zip(BADGES, results):
        text = f"{TICK if ok else CROSS if ok is False else '-'} {name}"
        w = draw.textlength(text, font=face)
        draw.rounded_rectangle([x, y, x + w + 24 * s, y + 44 * s], radius=10 * s, fill=PASS_RGB if ok else FAIL_RGB if ok is False else (90, 94, 99))
        draw.text((x + 12 * s, y + 7 * s), text, font=face, fill=(255, 255, 255))
        x += w + 36 * s
    return y + 56 * s


def overlay(frame, s, side=None, result=None, lines=(), badges=None, picked=None, reject=False, speed=None):
    """A sim view's labels: the before or after label large with the model name under it, the result in green or red,
    the four badges, number lines; how it was picked and the checker note at the top right; the disclosure and the
    speed at the bottom left."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    y = 26 * s
    if side:
        label, model, rgb = side
        y = box(draw, (34 * s, y), label, 56 * s, bg=rgb, bold=True, pad=14 * s)
        y = box(draw, (34 * s, y), model, 28 * s, fg=(232, 234, 237), pad=8 * s)
    if result:
        ok, text = result
        y = box(draw, (34 * s, y), f"{TICK if ok else CROSS} {text}", 32 * s, bg=PASS_RGB if ok else FAIL_RGB, bold=True, pad=10 * s)
    if badges is not None:
        y = badge_row(draw, 34 * s, y, badges, s)
    for line in lines:
        y = box(draw, (34 * s, y), line, 28 * s, pad=9 * s)
    ry = 26 * s
    for text in ([picked] if picked else []) + ([REJECT_NOTE] if reject else []):
        ry = box(draw, (w - 30 * s, ry), text, 24 * s, fg=(232, 234, 237), right=True, pad=8 * s)
    box(draw, (30 * s, h - 200 * s), SIM_NOTE + (f"  |  {speed}" if speed else ""), 22 * s, fg=(220, 222, 226), pad=7 * s)
    return np.asarray(image)


def checks_of(spec_text, task, sizes, arm, menagerie):
    """The four badge results of one answer: valid output, sizes in range, scene settles, arm places it."""
    from scenespec.geometry import Contract, check_geometry      # noqa: PLC0415
    from scenespec.simcheck import check_sim      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    try:
        spec = parse_spec(spec_text)
    except SpecError:
        return [False, None, None, None]
    geometry = check_geometry(spec, Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"]), sizes)
    sizes_ok = geometry.get("object_size_plausible") is not False and geometry.get("target_size_plausible") is not False
    try:
        settles = all(check_sim(spec, task["contract"]["relation"], Path(menagerie))[0].values())
    except Exception:      # noqa: BLE001 - the compiler refuses it
        settles = False
    return [True, sizes_ok, settles, None if arm is None else all(arm.values())]


def sim_frames(scene, states, w, h, seconds, share0=0.0, share1=1.0):
    """Frames of a recorded attempt between two shares of it, the camera at one distance so sizes compare."""
    player = stage.Player(scene, w, h)
    n = round(seconds * FPS)
    for f in range(n):
        share = share0 + (share1 - share0) * f / max(1, n - 1)
        yield player.frame(states[min(len(states) - 1, int(share * (len(states) - 1)))], 150 - 6 * share, distance=0.95, lookat=close_lookat(scene, share * 0.6))
    player.close()


def speed_of(states, seconds, share0=0.0, share1=1.0):
    ratio = (share1 - share0) * len(states) * REC_DT / seconds
    return "real speed" if abs(ratio - 1) < 0.05 else f"{ratio:.1f}x speed"


GHOST_NOTE = "faint boxes: real size range, smallest and largest"


def ghosts_of(r):
    """The faint boxes of an object-size error: the smallest and largest real size, beside the object."""
    if r.get("part") != "object":
        return ()
    ref = sizes_ref()["objects"][r["task"]["object_name"]]
    return ((sorted(ref["low"], reverse=True), 0.40), (sorted(ref["high"], reverse=True), 0.25))


def scene_of(spec_text, task, ghosts=()):
    from scenespec.spec import parse_spec      # noqa: PLC0415

    spec = parse_spec(spec_text)
    place = [(size, (spec.object.xy_m[0] + 0.1 + 0.07 * k, spec.object.xy_m[1] - 0.12), alpha) for k, (size, alpha) in enumerate(ghosts)]
    scene = stage.Scene(spec, task, os.environ["SCENESPEC_MENAGERIE"], ghosts=place)
    states, arm = scene.attempt()
    return scene, states, arm


def sizes_ref():
    return json.loads((HERE.parents[0] / "data" / "sizes_v3_names_reviewed.json").read_text())


def card(sink, lines, seconds, s, sizes=(72, 40)):
    """A text card: (text, size, colour) lines, centred."""
    image = Image.new("RGB", (round(W * s), round(H * s)), (18, 20, 24))
    draw = ImageDraw.Draw(image)
    y = image.height / 2 - sum(size * 1.6 for _, size, _ in lines) * s / 2
    for text, size, rgb in lines:
        face = font(size * s, bold=size >= 56)
        draw.text(((image.width - draw.textlength(text, font=face)) / 2, y), text, font=face, fill=rgb)
        y += size * 1.6 * s
    frame = np.asarray(image)
    for _ in range(round(seconds * FPS)):
        sink.add(frame)


def hold(sink, path, seconds, s):
    frame = np.asarray(Image.open(path).convert("RGB").resize((round(W * s), round(H * s))))
    for _ in range(round(seconds * FPS)):
        sink.add(frame)


def before_view(sink, r, seconds, s, picked, size_line=True):
    """One base answer on the full screen: the arm trying, the first failed check in red."""
    scene, states, arm = scene_of(r["base_spec"], r["task"], ghosts_of(r))
    results = checks_of(r["base_spec"], r["task"], sizes_ref(), arm, os.environ["SCENESPEC_MENAGERIE"])
    check = r["base_reason"].split(":", 1)[1].split(",")[0]
    speed = speed_of(states, seconds)
    lines = ([r["size_line"]] if size_line and r.get("size_line") else []) + ([GHOST_NOTE] if ghosts_of(r) else [])
    for image in sim_frames(scene, states, round(W * s), round(H * s), seconds):
        image = overlay(image, s, side=BEFORE, result=(False, f"fails: {check}"), badges=results, lines=lines, picked=picked, reject=True, speed=speed)
        sink.add(note(stage.caption(image, r["task"]["text"], scale=s), scene, s))
    return dict(task_id=r["id"], sentence=r["task"]["text"], model=BEFORE[1], failed_check=check, badges=dict(zip(BADGES, results)), arm=arm, speed=speed, source=r["base_source"], how_picked=picked)


def clip_h1(sink, shots, s):
    r = next(w for w in shots["worst_size"] if w["id"] == shots["opening"])
    picked = f"picked: largest size error ({r['ratio']}x off) of {shots['size_failures_ranked']} base size failures"
    return [dict(shot=1, **before_view(sink, r, 5.0, s, picked), rule=shots["rules"]["opening"])]


def clip_t2(sink, shots, s):
    card(sink, [("Same model, same sentence.", 64, (255, 255, 255)), ("Left: before fine-tuning. Right: after.", 48, (189, 193, 198))], 2.5, s)
    return [dict(shot=2, model="", vo_gap=[0.0, 2.5])]


def raw_answer(sink, r, seconds, s, label=None):
    """A base answer that builds no scene: the raw answer, the bad field in red."""
    image = Image.new("RGB", (round(W * s), round(H * s)), (18, 20, 24))
    draw = ImageDraw.Draw(image)
    y = box(draw, (34 * s, 26 * s), BEFORE[0], 56 * s, bg=BEFORE[2], bold=True, pad=14 * s)
    y = box(draw, (34 * s, y), BEFORE[1], 28 * s, fg=(232, 234, 237), pad=8 * s)
    check = label or r["base_reason"].split(":", 1)[1]
    y = box(draw, (34 * s, y), f"{CROSS} fails: {check}: no scene is built", 32 * s, bg=FAIL_RGB, bold=True, pad=10 * s)
    badge_row(draw, 34 * s, y, [False, None, None, None], s)
    face = font(30 * s)
    field = re.search(r'"shape":\s*"[^"]*"', r["raw"]).group(0)          # the field stage 1 refuses
    yy = 420 * s
    for line in stage.wrap(draw, r["raw"].replace(field, field.replace(" ", "\u00a0")), face, image.width - 200 * s):
        line = line.replace("\u00a0", " ")
        x = 100 * s
        for k, part in enumerate(line.split(field) if field in line else [line]):
            if k:
                draw.text((x, yy), field, font=face, fill=(242, 139, 130))
                draw.line([x, yy + 38 * s, x + draw.textlength(field, font=face), yy + 38 * s], fill=(242, 139, 130), width=max(2, round(3 * s)))
                x += draw.textlength(field, font=face)
            draw.text((x, yy), part, font=face, fill=(232, 234, 237))
            x += draw.textlength(part, font=face)
        yy += 46 * s
    frame = stage.caption(np.asarray(image), r["task"]["text"], scale=s)
    for _ in range(round(seconds * FPS)):
        sink.add(frame)
    return dict(task_id=r["id"], sentence=r["task"]["text"], model=BEFORE[1], failed_check=check, source=r["base_source"], how_picked=shots_rule("broken"))


SHOTS = {}


def shots_rule(key):
    return SHOTS.get("rules", {}).get(key, "")


def clip_pr3(sink, shots, s):
    rows, t = [], 0.0
    others = [w for w in shots["worst_size"] if w["id"] != shots["opening"]]
    for k, r in enumerate(others):
        rows.append(dict(shot=3, part="worst size error", start_in_clip=t, **before_view(sink, r, 2.5, s, f"picked: 5 largest size errors of {shots['size_failures_ranked']} base size failures")))
        t += 2.5
    for r in shots["worst_fit"]:
        rows.append(dict(shot=3, part="worst fit", start_in_clip=t, **before_view(sink, r, 2.5, s, "picked: first 2 base fit failures in task id order")))
        t += 2.5
    rows.append(dict(shot=3, part="broken output", start_in_clip=t, **raw_answer(sink, shots["broken"], 2.5, s)))
    t += 2.5
    hold(sink, ASSETS / "failure_bar.png", 3.0, s)
    rows.append(dict(shot=3, part="failure bar", start_in_clip=t, model=BEFORE[1], numbers=shots["failure_bar"], vo_gap=[t, t + 3.0]))
    return rows


def clip_w4(sink, shots, s):
    for step, seconds in ((0, 2.0), (1, 4.0), (2, 4.0)):
        hold(sink, ASSETS / f"size_chart_{step}.png", seconds, s)
    return [dict(shot=4, model=f"{BEFORE[1]} and {AFTER[1]}", size_band=shots["size_band"], rule=shots["rules"]["size_chart"], vo_gap=[0.0, 10.0])]


def number_line(r):
    from scenespec.spec import parse_spec      # noqa: PLC0415

    b, e = parse_spec(r["base_spec"]), parse_spec(r["spec"])
    if r["part"] == "object":
        lo, hi = r["real_longest_m"]
        return f"{r['task']['object_name']}: before {max(b.object.size_m):.2f} m, after {max(e.object.size_m):.2f} m, real {lo:.2f} to {hi:.2f} m"
    word = r["size_line"].split(":")[0]
    rng = re.search(r"real ([0-9.]+) to ([0-9.]+) m", r["size_line"])
    value = (lambda spec: spec.target.height_m) if "height" in word else (lambda spec: spec.target.half_m)
    return f"{word}: before {value(b):.3f} m, after {value(e):.3f} m, real {rng.group(1)} to {rng.group(2)} m"


def clip_f5(sink, shots, s):
    rows, men, ref = [], os.environ["SCENESPEC_MENAGERIE"], sizes_ref()
    half = round(W * s) // 2
    for r in shots["worst_size"]:
        (bs, bst, barm), (es, est, earm) = scene_of(r["base_spec"], r["task"], ghosts_of(r)), scene_of(r["spec"], r["task"], ghosts_of(r))
        bres, eres = checks_of(r["base_spec"], r["task"], ref, barm, men), checks_of(r["spec"], r["task"], ref, earm, men)
        line, check = number_line(r), r["base_reason"].split(":", 1)[1].split(",")[0]
        speed = speed_of(est, 3.0)
        for left, right in zip(sim_frames(bs, bst, half, round(H * s), 3.0), sim_frames(es, est, half, round(H * s), 3.0)):
            left = note(overlay(left, s * 0.62, side=BEFORE, result=(False, f"fails: {check}"), badges=bres, reject=True, speed=speed), bs, s * 0.62)
            right = note(overlay(right, s * 0.62, side=AFTER, result=(True, "passes"), badges=eres, speed=speed), es, s * 0.62)
            frame = np.concatenate([left, right], 1)
            frame[:, half - 2: half + 2] = 255
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            box(draw, (round(W * s) / 2 - draw.textlength(line, font=font(30 * s)) / 2 - 12 * s, H * s - 280 * s), line, 30 * s, bg=(16, 18, 22), pad=10 * s)
            sink.add(stage.caption(np.asarray(image), r["task"]["text"], scale=s))
        rows.append(dict(shot=5, start_in_clip=3.0 * len(rows), task_id=r["id"], sentence=r["task"]["text"], number_line=line, model=f"left: {BEFORE[1]}, right: {AFTER[1]} (donor vote)", badges_before=dict(zip(BADGES, bres)),
                         badges_after=dict(zip(BADGES, eres)), source=f"{r['base_source']}; {r['source']}", how_picked="the 5 largest size errors (shot 3)", speed=speed))
    return rows


def clip_o6(sink, shots, s):
    """One take at real speed: the sentence typed, the answer filling in, the scene building, the badges turning green,
    the arm placing the object."""
    from scenespec.spec import parse_spec      # noqa: PLC0415

    c = json.loads((HERE / "shots_v4.json").read_text())["shot1"]
    scene = stage.Scene(parse_spec(c["spec"]), c["task"], os.environ["SCENESPEC_MENAGERIE"])
    states, arm = scene.attempt()
    w, h = round(W * s), round(H * s)
    player, lines = stage.Player(scene, w, h), fields(c["spec"])
    build, badge0, arm0 = 2.3, 2.9, 4.1
    arm_seconds = 0.86 * len(states) * REC_DT          # real speed, up to the release and the retreat
    total = arm0 + arm_seconds
    results = checks_of(c["spec"], c["task"], sizes_ref(), arm, os.environ["SCENESPEC_MENAGERIE"])
    for f in range(round(total * FPS)):
        t = f / FPS
        if t < arm0:
            lift = dict(target=stage.drop(t, build), objects=stage.drop(t, build + 0.3)) if t < build + 0.6 else None
            image = player.frame(states[0], 150, distance=0.75, lift=lift, lookat=close_lookat(scene, 0.0))
        else:
            share = (t - arm0) / (len(states) * REC_DT)
            distance, look = pick_camera(scene, share)
            image = player.frame(states[min(len(states) - 1, int(share * (len(states) - 1)))], 150 - 6 * share, distance=distance, lookat=look)
        if t < build:
            image = (image * 0.45).astype(np.uint8)
        image = panel(image, lines, min(len(lines), int(max(0.0, t - 0.6) / 1.5 * len(lines))), s)
        lit = 0 if t < badge0 else min(4, int((t - badge0) / 0.3) + 1)
        image = overlay(image, s, side=AFTER, badges=[results[k] if k < lit else None for k in range(4)], picked="one take, real speed", speed="real speed")
        sink.add(note(stage.caption(image, c["task"]["text"], typed=min(1.0, t / 1.0), scale=s), scene, s))
    player.close()
    return [dict(shot=6, task_id=c["id"], sentence=c["task"]["text"], model=AFTER[1] + " (donor vote)", badges=dict(zip(BADGES, results)), arm=arm, speed="real speed", source=c["source"])]


def wall(sink, shots, s, tiles_folder, walls, seconds, legend=""):
    """Every task as a tile, before on the left and after on the right, with the counters climbing."""
    tiles = {}
    for folder in str(tiles_folder).split(os.pathsep):          # later folders override earlier ones
        for path in sorted(Path(folder).glob("*.npz")):
            tiles.update(dict(np.load(path)))
    w, h = round(W * s), round(H * s)
    half = w // 2
    out = []
    for wl, length in zip(walls, seconds):
        n = len(wl["rows"])
        area_w, area_h = half - 40, h - 330 * s
        cols = max(1, int(np.ceil(np.sqrt(n * area_w / area_h / (16 / 9)))))
        rows_n = int(np.ceil(n / cols))
        tw = area_w // cols
        th = min(int(area_h // rows_n), round(tw * 9 / 16))
        tw = round(th * 16 / 9)
        glyph = font(max(10, th * 0.42), bold=True)

        def done(key, ok):
            img = Image.fromarray(tiles[key]).resize((tw - 2, th - 2)) if key in tiles else Image.new("RGB", (tw - 2, th - 2), (60, 62, 66))
            d = ImageDraw.Draw(img)
            rgb = PASS_RGB if ok else FAIL_RGB
            d.rectangle([0, 0, tw - 3, th - 3], outline=rgb, width=max(2, th // 14))
            r = max(6, round(th * 0.26))
            d.ellipse([tw - 4 - 2 * r, 2, tw - 4, 2 + 2 * r], fill=rgb)
            d.text((tw - 4 - r, 2 + r), TICK if ok else CROSS, font=glyph, fill=(255, 255, 255), anchor="mm")
            return np.asarray(img)

        prefix = wl["name"][:8]
        ready = {(r["id"], who): done(f"{prefix}|{r['id']}|{who}", r[f"{who}_ok"]) for r in wl["rows"] for who in ("base", "ours")}
        reveal = length - 1.2
        for f in range(round(length * FPS)):
            t = f / FPS
            shown = min(n, int(n * t / reveal))
            canvas = np.full((h, w, 3), 22, np.uint8)
            counts = [0, 0]
            for side, who in enumerate(("base", "ours")):
                for i, r in enumerate(wl["rows"]):
                    cx, cy = int(side * half + 20 + (i % cols) * tw), int(300 * s + (i // cols) * th)
                    if i < shown:
                        counts[side] += r[f"{who}_ok"]
                        canvas[cy: cy + th - 2, cx: cx + tw - 2] = ready[r["id"], who]
                    else:
                        canvas[cy: cy + th - 2, cx: cx + tw - 2] = 40
            image = Image.fromarray(canvas)
            draw = ImageDraw.Draw(image)
            for side, (label, model, rgb) in enumerate((BEFORE, AFTER)):
                x0 = side * half + 34 * s
                y = box(draw, (x0, 24 * s), label, 46 * s, bg=rgb, bold=True, pad=12 * s)
                y = box(draw, (x0, y), model, 24 * s, fg=(232, 234, 237), pad=7 * s)
                draw.text((x0, y + 4 * s), f"{label.split()[0]}: {counts[side]} of {n} pass", font=font(40 * s, True), fill=(255, 255, 255))
            caption = wl["name"] + (f"   |   {legend}" if legend else "")
            draw.text((w / 2 - draw.textlength(caption, font=font(28 * s)) / 2, h - 64 * s), caption, font=font(28 * s), fill=(220, 222, 226))
            frame = np.asarray(image).copy()
            frame[:, half - 2: half + 2] = 90
            sink.add(frame)
        out.append(dict(wall=wl["name"], tasks=n, before_passed=sum(r["base_ok"] for r in wl["rows"]), after_passed=sum(r["ours_ok"] for r in wl["rows"]), seconds=length))
    return out


def clip_pf7(sink, shots, s, tiles_folder):
    card(sink, [("Passes = valid output, sizes in range,", 54, (255, 255, 255)), ("scene builds and settles, arm picks and places it.", 54, (255, 255, 255))], 3.0, s)
    rows = [dict(shot=7, part="definition", start_in_clip=0.0, vo_gap=[0.0, 3.0])]
    walls = tile_rows(shots)
    t = 3.0
    for info in wall(sink, shots, s, tiles_folder, walls, (6.0, 3.5, 3.5)):
        rows.append(dict(shot=7, part="wall", start_in_clip=t, model=f"left: {BEFORE[1]}, right: {AFTER[1]}", **info, rule="every task"))
        t += info["seconds"]
    hold(sink, ASSETS / "fresh_bar.png", 3.0, s)
    rows.append(dict(shot=7, part="1,000 fresh items", start_in_clip=t, numbers={"before fine-tuning": 156, "after fine-tuning": 690, "gpt-6.2-sol few-shot": 677, "grok-4.7 few-shot": 567}))
    return rows


def clip_of8(sink, shots, s):
    rows, men, ref = [], os.environ["SCENESPEC_MENAGERIE"], sizes_ref()
    for r in shots["ours"]:
        scene, states, arm = scene_of(r["spec"], r["task"])
        results = checks_of(r["spec"], r["task"], ref, arm, men)
        speed = speed_of(states, 4.0)
        for image in sim_frames(scene, states, round(W * s), round(H * s), 4.0):
            image = overlay(image, s, side=AFTER, result=(False, f"after fine-tuning: still fails: {r['failed_check']}"), badges=results, picked="picked: first 2 dev failures of ours, one per check", reject=True, speed=speed)
            sink.add(note(stage.caption(image, r["task"]["text"], scale=s), scene, s))
        rows.append(dict(shot=8, start_in_clip=4.0 * len(rows), task_id=r["id"], sentence=r["task"]["text"], model=AFTER[1] + " (donor vote)", failed_check=r["failed_check"], badges=dict(zip(BADGES, results)), arm=arm, speed=speed, source=r["source"]))
    return rows


def clip_r9(sink, shots, s):
    """Real next to sim: the pairs whose object has a same-kind library match (shots_v7.json, real_next_to_sim)."""
    from scenespec.spec import parse_spec      # noqa: PLC0415

    os.environ["VIDEO_LIBRARY_STRICT"] = "1"
    rows = []
    w, h = round(W * s), round(H * s)
    for p in shots["real_next_to_sim"]["pairs"]:
        scene = stage.Scene(parse_spec(p["spec"]), p["task"], os.environ["SCENESPEC_MENAGERIE"])
        player = stage.Player(scene, w // 2, h)
        states = scene.settle(0.1)
        real = Image.open(HERE / p["real"]).convert("RGB")
        fit = min((w // 2) / real.width, h / real.height)
        real = np.asarray(real.resize((round(real.width * fit), round(real.height * fit))))
        left = np.full((h, w // 2, 3), 24, np.uint8)
        top, x0 = (h - real.shape[0]) // 2, (w // 2 - real.shape[1]) // 2
        left[top: top + real.shape[0], x0: x0 + real.shape[1]] = real
        limage = Image.fromarray(left)
        box(ImageDraw.Draw(limage), (30 * s, 26 * s), f"DROID episode {p['episode']} (lerobot/droid_100)", 26 * s, pad=8 * s)
        for f in range(round(3.0 * FPS)):
            right = player.frame(states[0], 150 - 6 * f / (3.0 * FPS), distance=1.0)
            rimage = Image.fromarray(right)
            d = ImageDraw.Draw(rimage)
            box(d, (30 * s, 26 * s), "Gemma 4 26B + earlier adapter (v11), scale run", 26 * s, pad=8 * s)
            box(d, (30 * s, h - 200 * s), "simulation; no arm motion", 22 * s, pad=7 * s)
            frame = np.concatenate([np.asarray(limage), note(np.asarray(rimage), scene, s * 0.62)], 1)
            frame[:, w // 2 - 2: w // 2 + 2] = 255
            sink.add(stage.caption(frame, p["sentence"], scale=s))
        player.close()
        rows.append(dict(shot=9, part="real next to sim", task_id=p["id"], sentence=p["sentence"], model="left: a DROID frame; right: Gemma 4 26B + earlier adapter (v11), fast donors (scale run)", shapes=scene.shapes))
    return rows


def clip_e10(sink, shots, s):
    card(sink, [("Dev tasks: before 75, after 220 of 257", 52, (255, 255, 255)), ("New object names: before 59, after 168 of 210", 52, (255, 255, 255)),
                ("Multi-object: before 14, after 155 of 300 (before: base with examples)", 40, (232, 234, 237)), ("Fresh items: before 156, after 690 of 1,000", 52, (255, 255, 255)),
                ("6,000 scenes, 97 percent pass, about a quarter cent each", 40, (189, 193, 198))], 3.0, s)
    return [dict(shot=10, model="numbers from competition/submission.yaml and competition/writeup_material", vo_gap=[0.0, 3.0])]


def clip_loop(out, shots):
    """10 s for social posts, 1280 x 720: the opening base answer beside its fixed version, crossfaded so it loops."""
    r = next(w for w in shots["worst_size"] if w["id"] == shots["opening"])
    w, h, s = 1280, 720, 1280 / W
    (bs, bst, _), (es, est, _) = scene_of(r["base_spec"], r["task"], ghosts_of(r)), scene_of(r["spec"], r["task"], ghosts_of(r))
    seconds, fade = 10.0, 15
    line = number_line(r)
    check = r["base_reason"].split(":", 1)[1].split(",")[0]

    def frames():
        for left, right in zip(sim_frames(bs, bst, w // 2, h, seconds + fade / FPS), sim_frames(es, est, w // 2, h, seconds + fade / FPS)):
            left = overlay(left, s * 0.7, side=BEFORE, result=(False, f"fails: {check}"), reject=True, speed=speed_of(bst, seconds))
            right = overlay(right, s * 0.7, side=AFTER, result=(True, "passes"), speed=speed_of(est, seconds))
            frame = np.concatenate([left, right], 1)
            frame[:, w // 2 - 1: w // 2 + 1] = 255
            image = Image.fromarray(frame)
            box(ImageDraw.Draw(image), (w / 2 - 320, h - 170), line, 22, pad=8)
            yield stage.caption(np.asarray(image), r["task"]["text"], scale=s)

    all_frames = list(frames())          # about 315 frames of 1280 x 720
    n = round(seconds * FPS)
    sink = Sink(Path(out) / "loop.mp4", w, h)
    for i in range(n):
        frame = all_frames[i]
        if i < fade:          # the start fades in from the frames after the end, so the last frame runs into the first
            a = i / fade
            frame = (a * frame + (1 - a) * all_frames[n + i]).astype(np.uint8)
        sink.add(frame)
    info = sink.close()
    return info, [dict(shot="loop", task_id=r["id"], sentence=r["task"]["text"], number_line=line, model=f"left: {BEFORE[1]}, right: {AFTER[1]}")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("clip",))
    ap.add_argument("--clip", required=True)
    ap.add_argument("--shots", default=str(HERE / "shots_v7.json"))
    ap.add_argument("--tiles", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    use_library()
    shots = json.loads(Path(args.shots).read_text())
    SHOTS.update(shots)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.clip == "loop":
        info, rows = clip_loop(out, shots)
    else:
        sink = Sink(out / f"{args.clip}.mp4", round(W * args.scale) // 2 * 2, round(H * args.scale))
        work = dict(h1=lambda: clip_h1(sink, shots, args.scale), t2=lambda: clip_t2(sink, shots, args.scale), pr3=lambda: clip_pr3(sink, shots, args.scale),
                    w4=lambda: clip_w4(sink, shots, args.scale), f5=lambda: clip_f5(sink, shots, args.scale), o6=lambda: clip_o6(sink, shots, args.scale),
                    pf7=lambda: clip_pf7(sink, shots, args.scale, args.tiles), of8=lambda: clip_of8(sink, shots, args.scale), r9=lambda: clip_r9(sink, shots, args.scale),
                    e10=lambda: clip_e10(sink, shots, args.scale))
        rows = work[args.clip]()
        info = sink.close()
    (out / f"{args.clip}.json").write_text(json.dumps(dict(clip=args.clip, **info, rows=rows), indent=1) + "\n")
    print(json.dumps(dict(clip=args.clip, **info, rows=len(rows))))


if __name__ == "__main__":
    main()
