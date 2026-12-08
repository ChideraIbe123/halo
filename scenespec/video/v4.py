"""Video v4: the improvement, in colour. Every scene is a saved output of the model named on screen (shots_v4.json).

    python -m scenespec.video.v4 tiles --rows <rows.json> --out <tiles.npz>          # small stills for the wall (CPU)
    python -m scenespec.video.v4 clip --clip p1 --shots scenespec/video/shots_v4.json --out <folder> [--tiles <folder>] [--scale 0.5]
Clips: p1 pipeline, p2a p2b p2c base beside ours (one per kind of base failure found), p3 colour reel, p4 scoreboard
wall (p4a dev, p4b new object names and multi-object), p5 multi-object scene, p7 end card. Shot 6 (real next to sim) is the v3 clip s5, reused.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scenespec.video import stage
from scenespec.video.make import BASE, BLUE, ENTRY, GREY, Sink, close_lookat, play_single, use_library
from scenespec.video.stage import FPS, H, W

PASS_RGB, FAIL_RGB = (24, 128, 56), (197, 34, 31)
TICK, CROSS = "✓", "✗"
SHAPE_NOTE = "shapes from NVIDIA USDCraft-10K, for looks; physics uses the predicted box"
STAGES = ("strict JSON", "geometry and sizes", "compiles and settles", "arm does the task")
TILE = (240, 135)
PICK_END, BACK_END, FAR_M = 0.48, 0.66, 0.75          # shares of the scripted attempt: the lift ends, the camera is back; the wide distance


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def pick_camera(scene, share):
    """(distance, lookat) of the close camera: near the held object during the pick, so the object's longest side is
    about a quarter of the frame height, then easing back during the carry to show the target."""
    longest = max(scene.spec.object.size_m)
    near = min(FAR_M, max(0.22, 4 * longest / (2 * np.tan(np.radians(scene.model.vis.global_.fovy) / 2))))
    if share < 0.15:
        distance = FAR_M + (near - FAR_M) * smooth(share / 0.15)
    else:
        distance = near + (FAR_M - near) * smooth((share - PICK_END) / (BACK_END - PICK_END))
    body = scene.model.body("obj").id
    a = smooth((share - PICK_END) / (BACK_END - PICK_END))
    tx, ty = scene.spec.target.xy_m
    return distance, (lambda data: (1 - a) * data.xpos[body] + a * np.array([tx, ty, 0.06]))


def mark(ok):
    return (PASS_RGB, TICK) if ok else (FAIL_RGB, CROSS)


def note(frame, scene, scale):
    """The shape caption, small, above the sentence band, when a library shape is drawn."""
    if not any(str(v).startswith("library") for v in scene.shapes.values()):
        return frame
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    face = stage.font(round(24 * scale))
    w = draw.textlength(SHAPE_NOTE, font=face)
    x, y = image.width - w - round(30 * scale), image.height - round(150 * scale)
    draw.rounded_rectangle([x - round(12 * scale), y - round(6 * scale), x + w + round(12 * scale), y + round(32 * scale)], round(8 * scale), fill=(16, 18, 22))
    draw.text((x, y), SHAPE_NOTE, font=face, fill=(220, 222, 226))
    return np.asarray(image)


def fields(spec_text):
    """[(line, highlight)] of a v0 answer, field by field; sizes and positions are highlighted."""
    d = json.loads(spec_text)
    o, t = d["object"], d["target"]
    fmt = lambda v: "[" + ", ".join(f"{x:g}" for x in v) + "]" if isinstance(v, list) else f"{v:g}" if isinstance(v, (int, float)) else str(v)      # noqa: E731
    return [("object", None), (f"  shape: {o['shape']}", None), (f"  size_m: {fmt(o['size_m'])}", "size"), (f"  xy_m: {fmt(o['xy_m'])}", "position"), (f"  yaw_rad: {fmt(o['yaw_rad'])}", None),
            ("target", None), (f"  kind: {t['kind']}", None), (f"  footprint: {t['footprint']}", None), (f"  half_m: {fmt(t['half_m'])}", "size"), (f"  height_m: {fmt(t['height_m'])}", "size"),
            (f"  xy_m: {fmt(t['xy_m'])}", "position")]


def panel(frame, lines, shown, scale):
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    face = stage.font(round(30 * scale))
    x0, y0, line_h = round(1180 * scale), round(200 * scale), round(44 * scale)          # below the badge row
    draw.rounded_rectangle([x0, y0, x0 + round(700 * scale), y0 + round((30 + line_h / scale * len(lines)) * scale)], round(14 * scale), fill=(16, 18, 22, 215))
    colours = dict(size=(253, 214, 99), position=(129, 201, 255))
    for k, (text, kind) in enumerate(lines[:shown]):
        draw.text((x0 + round(24 * scale), y0 + round(16 * scale) + k * line_h), text, font=face, fill=(*colours.get(kind, (232, 234, 237)), 255))
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))


def badges(frame, lit, scale, y_row=1):
    """The four checks as badges at the top left; the first `lit` are green with a tick."""
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    face = stage.font(round(28 * scale), bold=True)
    x, y = round(40 * scale), round((36 + 70 * y_row) * scale)
    for k, name in enumerate(STAGES):
        text = f"{TICK if k < lit else ' '} {k + 1} {name}"
        w = draw.textlength(text, font=face)
        draw.rounded_rectangle([x, y, x + w + round(28 * scale), y + round(48 * scale)], round(10 * scale), fill=PASS_RGB if k < lit else (90, 94, 99))
        draw.text((x + round(14 * scale), y + round(8 * scale)), text, font=face, fill=(255, 255, 255))
        x += w + round(44 * scale)
    return np.asarray(image)


def clip_p1(sink, shots, scale):
    """Pipeline: the sentence is typed, the answer appears field by field, the scene builds from it, four badges turn
    green one at a time, the arm picks and places."""
    from scenespec.spec import parse_spec      # noqa: PLC0415

    c = shots["shot1"]
    scene = stage.Scene(parse_spec(c["spec"]), c["task"], os.environ["SCENESPEC_MENAGERIE"])
    states, checks = scene.attempt()
    w, h = round(W * scale), round(H * scale)
    player, lines = stage.Player(scene, w, h), fields(c["spec"])
    total, build, badge0, arm0 = 9.0, 2.3, 3.0, 4.0
    for f in range(round(total * FPS)):
        t = f / FPS
        if t < build + 0.6:
            lift = dict(target=stage.drop(t, build), objects=stage.drop(t, build + 0.3))
            image = player.frame(states[0], 150, distance=FAR_M, lift=lift, lookat=close_lookat(scene, 0.0))
        else:
            share = min(1.0, max(0.0, (t - arm0) / (total - arm0 - 0.3)))
            distance, lookat = pick_camera(scene, share)
            image = player.frame(states[min(len(states) - 1, int(share * (len(states) - 1)))], 150 - 6 * share, distance=distance, lookat=lookat)
        if t < build:
            image = (image * 0.45).astype(np.uint8)          # the model is still writing: the scene is not built yet
        image = panel(image, lines, min(len(lines), int(max(0.0, t - 0.6) / 1.5 * len(lines))), scale)
        image = badges(image, min(4, max(0, int((t - badge0) / 0.3) + 1)) if t >= badge0 else 0, scale)
        image = stage.caption(image, c["task"]["text"], typed=min(1.0, t / 1.0), tags=[(ENTRY, BLUE, "left", 0)], scale=scale)
        sink.add(note(image, scene, scale))
    player.close()
    return [dict(shot=1, task_id=c["id"], sentence=c["task"]["text"], model=ENTRY + " (donor vote)", source=c["source"], shapes=scene.shapes, arm=checks, rule=shots["rules"]["shot1"])]


def raw_box(frame, text, scale):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    face = stage.font(round(24 * scale))
    lines = stage.wrap(draw, text, face, image.width - round(120 * scale))[:6]
    x0, y0 = round(40 * scale), round(300 * scale)
    draw.rounded_rectangle([x0, y0, image.width - round(40 * scale), y0 + round((30 + 34 * len(lines)) * scale)], round(10 * scale), fill=(16, 18, 22))
    for k, line in enumerate(lines):
        draw.text((x0 + round(18 * scale), y0 + round(14 * scale) + round(34 * k * scale)), line, font=face, fill=(232, 234, 237))
    return np.asarray(image)


def clip_p2(sink, shots, which, scale):
    """Base beside ours for one kind of base failure; the failed check in red, a pass in green."""
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    c = shots["shot2"][which]
    men = os.environ["SCENESPEC_MENAGERIE"]
    w, h = round(W * scale) // 2, round(H * scale)
    ours_spec = parse_spec(c["spec"])
    ghosts = []
    if c["kind"] == "wrong size" and c.get("size_range_m"):
        low, high = sorted(c["size_range_m"]["low"], reverse=True), sorted(c["size_range_m"]["high"], reverse=True)
        ghosts = [(low, 0.18), (high, 0.10)]
    sides = []
    for spec_text, who in ((c["base_spec"], "base"), (c["spec"], "ours")):
        try:
            spec = parse_spec(spec_text)
        except SpecError:
            spec = None          # no scene is built: the table alone, and the raw answer
        shown = spec or ours_spec
        place = [(size, (shown.object.xy_m[0] + (0.1 + 0.07 * k), shown.object.xy_m[1] - 0.12), alpha) for k, (size, alpha) in enumerate(ghosts)]
        scene = stage.Scene(shown, c["task"], men, ghosts=place)
        if spec is None:
            states, checks = scene.settle(0.1), None
        else:
            states, checks = scene.attempt()
            if len(states) < 50:
                states = scene.settle(4.0)
        sides.append((scene, stage.Player(scene, w, h), states, checks, spec is None))
    play_s = 5.0
    for f in range(round(play_s * FPS)):
        t = f / FPS
        halves = []
        for (scene, player, states, _, empty), name, colour, who in zip(sides, (BASE, ENTRY), (GREY, BLUE), ("base", "ours")):
            share = min(1.0, t / (play_s - 0.4))
            k = min(len(states) - 1, int(share * (len(states) - 1)))
            lift = dict(target=50.0, objects=50.0) if empty else None
            image = player.frame(states[k], 150 - 6 * share, distance=0.95, lift=lift, lookat=close_lookat(scene, share * 0.6))
            if empty:
                image = raw_box((image * 0.6).astype(np.uint8), "base Gemma's answer: " + c["base_spec"].replace("\n", " ")[:300], scale)
            rgb, sign = mark(who == "ours")
            text = f"{sign} passes stages 1 to 3" if who == "ours" else f"{sign} fails: {c['failed_check']}" + (", no scene built" if empty else "")
            tags = [(name, colour, "left", 0), (text, rgb, "left", 1)]
            if ghosts:
                tags.append(("faint boxes: real size range, smallest and largest", GREY, "left", 2))
            halves.append(note(stage.caption(image, tags=tags, scale=scale), scene, scale))
        frame = np.concatenate(halves, 1)
        frame[:, w - 2: w + 2] = 255
        sink.add(stage.caption(frame, c["task"]["text"], scale=scale))
    for side in sides:
        side[1].close()
    return [dict(shot=2, kind=c["kind"], task_id=c["id"], sentence=c["task"]["text"], model=f"left: {BASE} (plain prompt), right: {ENTRY} (donor vote)", failed_check=c["failed_check"],
                 base_reason=c["base_reason"], source=f"{c['base_source']}; {c['source']}", size_range=c.get("size_range_m"), rule=shots["rules"]["shot2"])]


def clip_p3(sink, shots, scale):
    """Colour reel: one second for each of 12 entry scenes with a library shape, the arm placing the object."""
    from scenespec.spec import parse_spec      # noqa: PLC0415

    w, h = round(W * scale), round(H * scale)
    rows = []
    for c in shots["shot3"][: int(os.environ.get("V4_REEL_LIMIT", "12"))]:
        scene = stage.Scene(parse_spec(c["spec"]), c["task"], os.environ["SCENESPEC_MENAGERIE"])
        states, checks = scene.attempt()
        player = stage.Player(scene, w, h)
        for f in range(FPS):
            share = 0.30 + 0.50 * f / FPS          # the grasp and lift close up, then the carry and set-down
            distance, lookat = pick_camera(scene, share)
            image = player.frame(states[min(len(states) - 1, int(share * (len(states) - 1)))], 146, distance=distance, lookat=lookat)
            tags = [(ENTRY, BLUE, "left", 0), (f"{TICK} passes all four checks", PASS_RGB, "left", 1)]
            sink.add(note(stage.caption(image, c["task"]["text"], tags=tags, scale=scale), scene, scale))
        player.close()
        rows.append(dict(shot=3, task_id=c["id"], sentence=c["task"]["text"], model=ENTRY + " (donor vote)", source=c["source"], shapes=scene.shapes, library_shape=c["library_shape"], arm=checks))
    rows[0]["rule"] = shots["rules"]["shot3"]
    return rows


def tile_rows(shots):
    """Every task of the wall with both answers and both verdicts, from the saved results."""
    repo = Path(__file__).resolve().parents[2]
    res = lambda block: block["results"] if isinstance(block["results"], dict) else {r["id"]: r for r in block["results"]}      # noqa: E731
    read = lambda p: [json.loads(line) for line in (repo / p).read_text().splitlines() if line.strip()]      # noqa: E731
    load = lambda p: json.loads((repo / p).read_text())      # noqa: E731
    walls = []
    dev = load("scenespec/results/modal/m_m1_dev.json")
    base = load("scenespec/results/hf/o_base.json")
    tasks = read("scenespec/data/dev_v0_plus_dev2_v0.jsonl")
    order = sorted([t for t in tasks if t["id"].startswith("dev_v0_")], key=lambda t: t["id"]) + sorted([t for t in tasks if t["id"].startswith("dev2_v0_")], key=lambda t: t["id"])
    walls.append(dict(name="dev, 257 tasks", multi=False, rows=[dict(id=t["id"], task=t, base=base["outputs"][t["id"]]["greedy"], base_ok=bool(res(base)[t["id"]]["passed"]),
                                                                  ours=dev["donor_vote"]["donor_vote_outputs"][t["id"]]["greedy"], ours_ok=bool(res(dev["donor_vote"])[t["id"]]["passed"])) for t in order]))
    seta, seta_base = load("scenespec/results/modal/m_gate_a.json"), load("scenespec/results/base_set_a_rescored.json")          # base answers m_a_base.json, scored with the eval's --answers path
    items = sorted(read("scenespec/data/heldout_v2_set_a.jsonl"), key=lambda t: t["id"])
    walls.append(dict(name="new object names (held-out set A), 210 items", multi=False, rows=[dict(id=t["id"], task=t, base=seta_base["outputs"][t["id"]]["greedy"], base_ok=bool(res(seta_base)[t["id"]]["passed"]),
                                                                                                ours=seta["donor_vote"]["donor_vote_outputs"][t["id"]]["greedy"], ours_ok=bool(res(seta["donor_vote"])[t["id"]]["passed"])) for t in items]))
    mb, mt = load("scenespec/results/modal/m_m1b_base_fewshot.json")["outputs"], load("scenespec/results/modal/m_m1b_tuned.json")["outputs"]
    sb, st = load("scenespec/results/multi_v1b_base_fewshot_scored.json")["results"], load("scenespec/results/multi_v1b_tuned_scored.json")["results"]
    items = sorted(read("scenespec/multi/data/test_multi_v1b.jsonl"), key=lambda t: t["id"])
    text = lambda a: a if isinstance(a, str) else a["greedy"]      # noqa: E731
    walls.append(dict(name="multi-object, 300 items (base Gemma with examples)", multi=True, rows=[dict(id=t["id"], task=t, base=text(mb[t["id"]]), base_ok=bool(sb[t["id"]]["passed"]), ours=text(mt[t["id"]]),
                                                                                                    ours_ok=bool(st[t["id"]]["passed"])) for t in items]))
    return walls


def render_tiles(rows, out):
    """{key: small still} for each (wall, task, side); a key with no scene (the answer does not pass stage 1) is left out."""
    from scenespec.multi.spec import parse_spec as parse_multi      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    men = os.environ["SCENESPEC_MENAGERIE"]
    tiles = {}
    for r in rows:
        try:
            spec = (parse_multi if r["multi"] else parse_spec)(r["text"])
        except (SpecError, ValueError, KeyError, TypeError):
            continue
        try:
            scene = stage.Scene(spec, r["task"], men, multi=r["multi"])
            player = stage.Player(scene, *TILE)
            image = player.frame(scene.settle(0.05)[0], 146, distance=1.0 if r["multi"] else 0.62, lookat=None if r["multi"] else close_lookat(scene, 0.0))
            player.close()
            tiles[r["key"]] = image
        except Exception:      # noqa: BLE001 - a scene the compiler refuses: no tile
            continue
    np.savez_compressed(out, **tiles)
    return len(tiles)


def clip_p4(sink, shots, scale, tiles_folder, part="a"):
    """Scoreboard wall: every task as a small tile, base left and ours right, each turning to a tick or a cross as its
    result appears, the counters climbing."""
    w, h = round(W * scale), round(H * scale)
    tiles = {}
    for path in sorted(Path(tiles_folder).glob("*.npz")):
        tiles.update(dict(np.load(path)))
    walls = tile_rows(shots)
    seconds = (10.0, 4.5, 5.0)
    chosen = [0] if part == "a" else [1, 2]          # p4a: the dev wall; p4b: the new object names, then multi-object
    walls, seconds = [walls[k] for k in chosen], [seconds[k] for k in chosen]
    face, small = stage.font(round(40 * scale), bold=True), stage.font(round(26 * scale))
    out = []
    for wall, length in zip(walls, seconds):
        n = len(wall["rows"])
        half = w // 2
        cols = max(1, int(np.ceil(np.sqrt(n * (half - 40) / (h - 230) / (TILE[0] / TILE[1])))))
        rows_n = int(np.ceil(n / cols))
        tw = (half - 40) // cols
        th = min((h - 230) // rows_n, round(tw * TILE[1] / TILE[0]))
        tw = round(th * TILE[0] / TILE[1])
        prefix = wall["name"][:8]
        glyph = stage.font(max(10, round(th * 0.42)), bold=True)

        def revealed(key, ok):
            """A tile as it looks once its result is in: the still (or a dark tile when no scene was built), a coloured
            frame and a tick or a cross in a disc at its corner."""
            img = Image.fromarray(tiles[key]).resize((tw - 2, th - 2)) if key in tiles else Image.new("RGB", (tw - 2, th - 2), (60, 62, 66))
            d = ImageDraw.Draw(img)
            rgb, sign = mark(ok)
            d.rectangle([0, 0, tw - 3, th - 3], outline=rgb, width=max(2, th // 14))
            r = max(6, round(th * 0.26))
            d.ellipse([tw - 4 - 2 * r, 2, tw - 4, 2 + 2 * r], fill=rgb)
            d.text((tw - 4 - r, 2 + r), sign, font=glyph, fill=(255, 255, 255), anchor="mm")
            return np.asarray(img)

        done = {(r["id"], who): revealed(f"{prefix}|{r['id']}|{who}", r[f"{who}_ok"]) for r in wall["rows"] for who in ("base", "ours")}
        reveal = length - 1.5
        base_total, ours_total = sum(r["base_ok"] for r in wall["rows"]), sum(r["ours_ok"] for r in wall["rows"])
        frames = range(round(length * FPS))
        if os.environ.get("V4_STILL"):          # the preview: one frame with every result in
            frames = [round((reveal + 0.5) * FPS)]
        for f in frames:
            t = f / FPS
            shown = min(n, int(n * t / reveal))
            canvas = np.full((h, w, 3), 22, np.uint8)
            counts = [0, 0]
            for side, who in enumerate(("base", "ours")):
                x0 = side * half + 20
                for i, r in enumerate(wall["rows"]):
                    cx, cy = int(x0 + (i % cols) * tw), int(170 * scale + (i // cols) * th)
                    if i < shown:
                        counts[side] += r[f"{who}_ok"]
                        canvas[cy: cy + th - 2, cx: cx + tw - 2] = done[r["id"], who]
                    else:
                        canvas[cy: cy + th - 2, cx: cx + tw - 2] = 40
            image = Image.fromarray(canvas)
            draw = ImageDraw.Draw(image)
            draw.text((round(40 * scale), round(20 * scale)), wall["name"], font=small, fill=(189, 193, 198))
            for side, (label, colour) in enumerate(((BASE, GREY), (ENTRY, BLUE))):
                x0 = side * half + round(40 * scale)
                draw.text((x0, round(64 * scale)), f"{label}", font=small, fill=colour if side else (200, 200, 200))
                draw.text((x0, round(100 * scale)), f"{counts[side]} of {n} pass", font=face, fill=(255, 255, 255))
            frame = np.asarray(image).copy()
            frame[:, half - 2: half + 2] = 90
            frame = stage.caption(frame, scale=scale)
            legend = Image.fromarray(frame)
            d = ImageDraw.Draw(legend)
            d.text((w - round(560 * scale), round(20 * scale)), f"green {TICK} passes stages 1 to 3, red {CROSS} fails", font=small, fill=(189, 193, 198))
            sink.add(np.asarray(legend))
        out.append(dict(shot=4, wall=wall["name"], tasks=n, base_passed=base_total, ours_passed=ours_total, task_ids=[r["id"] for r in wall["rows"]],
                        model=f"left: {BASE}, right: {ENTRY}", rule=shots["rules"]["wall"]))
    return out


def clip_p5(sink, shots, scale):
    from scenespec.multi.spec import parse_spec      # noqa: PLC0415

    if "shot5_candidates" in shots:          # v6: the first candidate whose own recorded run passes every arm check; same-kind library matches only
        os.environ["VIDEO_LIBRARY_STRICT"] = "1"
        tried = []
        for c in shots["shot5_candidates"]:
            scene = stage.Scene(parse_spec(c["spec"]), c["task"], os.environ["SCENESPEC_MENAGERIE"], multi=True)
            _, checks = scene.attempt()
            tried.append(dict(id=c["id"], arm=checks))
            if all(checks.values()):
                break
        else:
            raise RuntimeError(f"no candidate's recorded run passes every arm check: {tried}")
        checks = play_single(sink, scene, c["task"]["text"], ENTRY, BLUE, scale, 8.5)          # the run recorded for the video
        assert all(checks.values()), checks
        return [dict(shot=5, task_id=c["id"], sentence=c["task"]["text"], model=ENTRY + " (multi-object format, plain prompt)", source=c["source"], shapes=scene.shapes, arm=checks,
                     library_matches=c["matches"], objects=c["objects"], candidates_tried=tried, rule=shots["rules"]["shot5"])]
    v3 = shots.get("shot5") or json.loads((Path(__file__).with_name("shots_v0.json")).read_text())["clips"]["shot3"]
    scene = stage.Scene(parse_spec(v3["spec"]), v3["task"], os.environ["SCENESPEC_MENAGERIE"], multi=True)
    checks = play_single(sink, scene, v3["task"]["text"], ENTRY, BLUE, scale, 8.5)
    return [dict(shot=5, task_id=v3["id"], sentence=v3["task"]["text"], model=ENTRY + " (multi-object format, plain prompt)", source=v3["source"], shapes=scene.shapes, arm=checks,
                 rule=shots.get("rules", {}).get("shot5", ""))]


def clip_p7(sink, shots, scale):
    """End card: the v3 numbers, with the small notes larger."""
    lines = json.loads((Path(__file__).with_name("shots_v0.json")).read_text())["clips"]["shot6"]
    w, h = round(W * scale), round(H * scale)
    card = Image.new("RGB", (w, h), (18, 20, 24))
    draw = ImageDraw.Draw(card)
    big, mid, small = stage.font(round(92 * scale), bold=True), stage.font(round(46 * scale)), stage.font(round(50 * scale))
    for k, (label, value, other) in enumerate(lines["lines"]):
        y = round((90 + 235 * k) * scale)
        draw.text((round(160 * scale), y + round(30 * scale)), label, font=mid, fill=(189, 193, 198))
        draw.text((round(740 * scale), y), value, font=big, fill=(255, 255, 255))
        draw.text((round(740 * scale), y + round(112 * scale)), other, font=small, fill=(200, 204, 209))
    frame = np.asarray(card)
    for _ in range(round(float(os.environ.get("V4_CARD_SECONDS", "3.0")) * FPS)):
        sink.add(frame)
    return [dict(shot=7, model="numbers from competition/submission.yaml and competition/writeup_material", source=lines["sources"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("tiles", "clip"))
    ap.add_argument("--clip")
    ap.add_argument("--shots", default=str(Path(__file__).with_name("shots_v4.json")))
    ap.add_argument("--rows")
    ap.add_argument("--tiles", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    use_library()          # library shapes wherever the lookup finds one (VIDEO_LIBRARY names the hook)
    if args.step == "tiles":
        print(json.dumps(dict(tiles=render_tiles(json.loads(Path(args.rows).read_text()), args.out))))
        return
    shots = json.loads(Path(args.shots).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sink = Sink(out / f"{args.clip}.mp4", round(W * args.scale) // 2 * 2, round(H * args.scale))
    if args.clip == "p1":
        rows = clip_p1(sink, shots, args.scale)
    elif args.clip in ("p2a", "p2b", "p2c", "p2d"):
        rows = clip_p2(sink, shots, "abcd".index(args.clip[2]), args.scale)
    elif args.clip == "p3":
        rows = clip_p3(sink, shots, args.scale)
    elif args.clip in ("p4a", "p4b"):
        rows = clip_p4(sink, shots, args.scale, args.tiles, args.clip[2])
    elif args.clip == "p5":
        rows = clip_p5(sink, shots, args.scale)
    else:
        rows = clip_p7(sink, shots, args.scale)
    info = sink.close()
    (out / f"{args.clip}.json").write_text(json.dumps(dict(clip=args.clip, **info, rows=rows), indent=1) + "\n")
    print(json.dumps(dict(clip=args.clip, **info, rows=len(rows))))


if __name__ == "__main__":
    main()
