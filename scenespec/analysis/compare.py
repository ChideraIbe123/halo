"""Comparison page and video: plain Gemma (no adapter) beside the official method (v3u with the self-splice). Made on
this machine from saved dev answers. No model is run, nothing is published, and the look is cosmetic only
(scenespec/analysis/look.py, with real shapes from scenespec/analysis/meshes.py drawn in looks-only mode: the box stays
the collision shape); scenes come from the unchanged compiler and verdicts from the unchanged checker.

The 12 rule tasks: the 257 dev tasks in order of the SHA-256 of "compare_v0:<task id>", the first 4 of each bucket
(seen object, unseen object, unseen pair). The outcome plays no part. The worked example is the first task in the
same order where plain Gemma's answer builds a scene but fails and the official answer passes. HAND lists the four
tasks picked by hand; the video shows the first three of them.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.compare --out scenespec/media/compare_v0
"""
import argparse
import collections
import hashlib
import html
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scenespec.analysis.look import FONT, HEIGHT, WIDTH, Scene
from scenespec.analysis.variants import DATA, RESULTS, score
from scenespec.spec import SpecError, dump_spec, parse_spec

OFFICIAL = "v3u, rule version: splice with chain"
SIDES = (("base", "Plain Gemma", (96, 100, 108)), ("ours", "Ours", (28, 104, 190)))
GROUPS = {"seen_object": "Object seen in training", "unseen_object": "Object never seen in training", "unseen_pair": "Object and target never seen together"}
HAND = ("dev2_v0_eggplant_02", "dev_v0_0000", "dev_v0_0158", "dev_v0_0152")
CLIP_FPS = 30
REASONS = ("Output is not a valid scene", "Object size is wrong", "Target size is wrong", "Object does not fit the target", "Object starts in or on the target", "Wrong kind of target",
           "Scene falls apart in the simulator")
CHECK = {"object_size_plausible": 1, "target_size_plausible": 2, "object_fits_target": 3, "graspable_width": 3, "not_in_goal_at_start": 4, "kind_matches_relation": 5}
ARM = {"path_reachable": "the arm cannot reach", "object_lifted": "the arm does not lift the object", "object_carried": "the object is dropped on the way", "goal_reached": "the object does not end up in place",
       "object_released": "the object stays in the gripper", "object_at_rest": "the object is still moving at the end"}


def reasons(row):
    """The plain-word failure reasons of one scored row, as indices into REASONS."""
    if row["passed"]:
        return []
    stage, _, names = row["reason"].partition(":")
    if stage == "stage1":
        return [0]
    if stage == "stage3":
        return [4 if names.startswith("not_in_goal") else 6]
    return sorted({CHECK[n.split("=")[0]] for n in names.split(",")})


def cm(values):
    return " × ".join(f"{100 * v:g}" for v in values)


def explain(row, task, sizes):
    """One plain sentence per failure reason, with the numbers behind it."""
    if row["passed"]:
        return ["passes every check"]
    ref, target, out = row["against_reference"], sizes["targets"][task["target_name"]], []
    for k in reasons(row):
        if k == 0:
            detail = row.get("detail", "").split(": ", 1)[-1]
            out.append(f"the output is not a valid scene ({detail})")
        elif k == 1:
            out.append(f"object size is wrong: it wrote {cm(ref['object_sorted_m'])} cm; a real {task['object_name']} is between {cm(ref['object_reference_low'])} and {cm(ref['object_reference_high'])} cm")
        elif k == 2:
            out.append(f"target size is wrong: it wrote {200 * ref['target_half_m']:g} cm across and {100 * ref['target_height_m']:g} cm tall; a real {task['target_name']} is "
                       f"{200 * target['half_m'][0]:g} to {200 * target['half_m'][1]:g} cm across and {100 * target['height_m'][0]:g} to {100 * target['height_m'][1]:g} cm tall")
        else:
            out.append(REASONS[k][0].lower() + REASONS[k][1:])
    return out


def no_scene_panel(tag, tag_rgb, why, answer):
    """A frame-sized card for an answer the compiler cannot build."""
    layer = Image.new("RGB", (WIDTH, HEIGHT), (38, 30, 32))
    d, big, mid, mono = ImageDraw.Draw(layer), ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 18), ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14)
    width = d.textlength(tag, font=mid)
    d.rounded_rectangle([10, 10, 26 + width, 40], 8, fill=tag_rgb)
    d.text((18, 15), tag, font=mid, fill=(255, 255, 255))
    d.text((28, 84), "No scene", font=big, fill=(255, 150, 140))
    d.text((28, 132), "This answer cannot be built into a scene:", font=mid, fill=(235, 235, 235))
    d.text((28, 158), why[:66], font=mid, fill=(235, 235, 235))
    d.text((28, 204), "What it wrote:", font=mid, fill=(170, 176, 186))
    for k in range(0, min(len(answer), 62 * 12), 62):
        d.text((28, 232 + 18 * (k // 62)), answer[k: k + 62], font=mono, fill=(210, 214, 220))
    return np.asarray(layer)


def render_job(job):
    """One task, both sides: a side-by-side poster and clip of the arm in each scene; a card where no scene exists."""
    warnings.filterwarnings("ignore")
    out, result, sides = Path(job["out"]), dict(id=job["id"]), []
    for side, tag, rgb in SIDES:
        try:
            scene = Scene(parse_spec(job["answers"][side]), job["task"], Path(job["menagerie"]), tag, rgb, mesh="looks")
        except SpecError as error:
            result[side] = dict(no_scene=str(error).split(": ", 1)[-1])
        except Exception as error:      # noqa: BLE001 - a spec the compiler refuses still gets a card
            result[side] = dict(no_scene=f"the compiler refused it: {error}")
        else:
            still = scene.still()
            checks, frames = scene.attempt()
            scene.close()
            result[side] = dict(arm=checks)
            sides.append([still] * 15 + (frames or [still]))
            continue
        sides.append([no_scene_panel(tag, rgb, result[side]["no_scene"], job["answers"][side])])
    steps = max(len(f) for f in sides)
    both = [np.hstack([f[min(k, len(f) - 1)] for f in sides]) for k in range(steps)]
    result["poster"], result["clip"] = f"pictures/{job['id']}.jpg", f"clips/{job['id']}.mp4"
    cv2.imwrite(str(out / result["poster"]), cv2.cvtColor(both[0], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    writer = cv2.VideoWriter(str(out / result["clip"]), cv2.VideoWriter_fourcc(*"avc1"), CLIP_FPS, (2 * WIDTH, HEIGHT))
    for frame in both + [both[-1]] * 45:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()
    if job["keep_frames"]:
        np.save(out / "clips" / f"{job['id']}.npy", np.stack(both))
    return result


def arm_words(checks):
    if checks is None:
        return "no scene, so nothing for the arm to try"
    failed = [ARM[k] for k, ok in checks.items() if not ok]
    return "the arm completes the task" if not failed else failed[0]


def text_layer(size, draw_on):
    layer = Image.new("RGB", size, (16, 18, 22))
    draw_on(ImageDraw.Draw(layer))
    return np.asarray(layer)


def video(tasks, rows, media, out, file):
    """Three tasks, about ten seconds each: both arms at once, then the checker's verdict on each side."""
    big, mid, small = (ImageFont.truetype(FONT, s) for s in (30, 22, 18))
    writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"avc1"), CLIP_FPS, (1280, 720))
    total = 0
    for number, task in enumerate(tasks, 1):
        frames = np.load(out / "clips" / f"{task['id']}.npy")
        steps = len(frames)

        def top(d):
            d.text((20, 14), f"Same sentence, two scene writers   ({number} of {len(tasks)})", font=small, fill=(170, 176, 186))
            d.text((20, 42), f"“{task['text']}”"[:84], font=big, fill=(255, 255, 255))
        header = text_layer((1280, 90), top)

        def bottom(done):
            def draw(d):
                for k, (side, label, _) in enumerate(SIDES):
                    x = 20 + 640 * k
                    d.text((x, 12), "Plain Gemma, no adapter" if side == "base" else "Ours: fine-tuned Gemma with the self-splice", font=mid, fill=(235, 238, 242))
                    if done:
                        row = rows[side][task["id"]]
                        ok = row["passed"] is True
                        d.rounded_rectangle([x, 48, x + 92, 86], 8, fill=(34, 150, 84) if ok else (200, 52, 44))
                        d.text((x + 16, 54), "PASS" if ok else "FAIL", font=mid, fill=(255, 255, 255))
                        words = "scene passes every check" if ok else REASONS[min(reasons(row), key=(0, 4, 3, 1, 2, 5, 6).index)].lower()
                        d.text((x + 106, 46), words[:48], font=small, fill=(235, 238, 242))
                        d.text((x + 106, 68), arm_words(media[task["id"]][side].get("arm"))[:48], font=small, fill=(170, 176, 186))
                    else:
                        d.text((x, 50), "the same scripted arm tries the task in the scene it wrote", font=small, fill=(170, 176, 186))
            return text_layer((1280, 150), draw)
        running, verdict = bottom(False), bottom(True)
        for step in [0] * 10 + list(range(steps)) + [steps - 1] * 66:
            writer.write(cv2.cvtColor(np.vstack([header, frames[step], verdict if step == steps - 1 else running]), cv2.COLOR_RGB2BGR))
            total += 1
    writer.release()
    return total / CLIP_FPS


def spec_diff(a_text, b_text):
    """Two specs as aligned lines of HTML; a value that differs between them is marked."""
    a, b = (json.loads(dump_spec(parse_spec(t))) for t in (a_text, b_text))

    def lines(mine, other):
        out = []
        for part in ("object", "target"):
            out.append(f'"{part}": {{')
            for key, value in mine[part].items():
                theirs = other[part][key]
                if isinstance(value, list):
                    cells = ", ".join(f"<mark>{v:g}</mark>" if v != w else f"{v:g}" for v, w in zip(value, theirs))
                    shown = f"[{cells}]"
                else:
                    text = json.dumps(value)
                    shown = f"<mark>{html.escape(text)}</mark>" if value != theirs else html.escape(text)
                out.append(f'  "{key}": {shown}')
            out.append("}")
        return "\n".join(out)
    return lines(a, b), lines(b, a)


def bars(counts, total, labels):
    """Horizontal bar pairs as HTML: one row per label, plain Gemma above ours."""
    out = []
    for label, pair in zip(labels, counts):
        rows = "".join(f'<div class="bar"><span class="fill {side}" style="width:{100 * n / total:.1f}%"></span><span class="n">{n}</span></div>' for (side, _, _), n in zip(SIDES, pair))
        out.append(f'<div class="barrow"><div class="barlabel">{html.escape(label)}</div><div class="barpair">{rows}</div></div>')
    return "".join(out)


def wrote(row):
    ref = row["against_reference"]
    return f"object {cm(ref['object_sorted_m'])} cm, target {200 * ref['target_half_m']:g} cm across and {100 * ref['target_height_m']:g} cm tall" if ref else "nothing that can be built"


def gauges(task, rows, sizes):
    """Each size the models wrote, on one line per quantity: the real-world range as a green band, plain Gemma's value
    as a diamond and ours as a dot. A value outside the band is marked with a cross."""
    obj, target = sizes["objects"][task["object_name"]], sizes["targets"][task["target_name"]]
    refs = {side: rows[side][task["id"]]["against_reference"] for side, _, _ in SIDES}
    value = lambda ref, k: None if ref is None else ref["object_sorted_m"][k] if k < 3 else 2 * ref["target_half_m"] if k == 3 else ref["target_height_m"]      # noqa: E731
    lines = [(f"{task['object_name']}: {word} side", obj["low"][k], obj["high"][k], k) for k, word in ((2, "longest"), (1, "middle"), (0, "shortest"))]
    lines += [(f"{task['target_name']}: width", 2 * target["half_m"][0], 2 * target["half_m"][1], 3), (f"{task['target_name']}: height", target["height_m"][0], target["height_m"][1], 4)]
    out = []
    for label, low, high, k in lines:
        values = {side: value(refs[side], k) for side in refs}
        top = 1.3 * max([high] + [v for v in values.values() if v is not None])
        x = lambda v: 8 + 584 * v / top      # noqa: E731,B023
        marks = ""
        for side, y in (("base", 13), ("ours", 31)):
            v = values[side]
            if v is None:
                continue
            bad = not low - 1e-9 <= v <= high + 1e-9
            shape = (f'<rect x="{x(v) - 6:.1f}" y="{y - 6}" width="12" height="12" transform="rotate(45 {x(v):.1f} {y})" class="m base{" off" if bad else ""}"/>' if side == "base"
                     else f'<circle cx="{x(v):.1f}" cy="{y}" r="7" class="m ours{" off" if bad else ""}"/>')
            anchor, dx = ("end", -12) if x(v) > 520 else ("start", 12)
            marks += shape + f'<text x="{x(v) + dx:.1f}" y="{y + 4}" text-anchor="{anchor}" class="{"offt" if bad else "t"}">{100 * v:g} cm{" ✗" if bad else ""}</text>'
        out.append(f'<div class="glabel">{html.escape(label)}<br><span>real: {100 * low:g} to {100 * high:g} cm</span></div>'
                   f'<svg viewBox="0 0 600 44" role="img" aria-label="{html.escape(label)}"><rect x="8" y="21" width="584" height="2" class="axis"/>'
                   f'<rect x="{x(low):.1f}" y="2" width="{max(3, x(high) - x(low)):.1f}" height="40" rx="4" class="band"/>{marks}</svg>')
    missing = [label for side, label, _ in SIDES if refs[side] is None]
    note = f'<p class="small">{missing[0]} wrote nothing that can be built, so it has no marks.</p>' if missing else ""
    return ('<p class="gkey"><span class="k band"></span>real-world range <span class="k d"></span>plain Gemma <span class="k c"></span>ours &nbsp; ✗ = outside the range</p>'
            f'<div class="gauges">{"".join(out)}</div>{note}')


def top_view(task, answer, row):
    """The table from above, to scale: the object and the target where the model put them."""
    try:
        spec = parse_spec(answer)
    except SpecError:
        return '<div class="tv none">no scene</div>'
    o, t = spec.object, spec.target
    failed = set(reasons(row))
    cx, cy = 100 * (o.xy_m[0] + t.xy_m[0]) / 2, 100 * (o.xy_m[1] + t.xy_m[1]) / 2
    px = lambda x, y: (150 - (100 * y - cy) * 3.2, 105 - (100 * x - cx) * 3.2)      # noqa: E731 - robot at the bottom, its forward direction up
    (ox, oy), (tx, ty) = px(*o.xy_m), px(*t.xy_m)
    half = 320 * t.half_m
    cls = "tgt" + (" bad" if 2 in failed else "")
    target = f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="{half:.1f}" class="{cls}"/>' if t.footprint == "round" else f'<rect x="{tx - half:.1f}" y="{ty - half:.1f}" width="{2 * half:.1f}" height="{2 * half:.1f}" class="{cls}"/>'
    lx, ly = 320 * o.size_m[0], 320 * o.size_m[1]
    cls = "obj" + (" bad" if failed & {1, 3, 4} else "")
    obj = f'<rect x="{ox - ly / 2:.1f}" y="{oy - lx / 2:.1f}" width="{ly:.1f}" height="{lx:.1f}" transform="rotate({-np.degrees(o.yaw_rad):.1f} {ox:.1f} {oy:.1f})" class="{cls}"/>'
    grid = "".join(f'<line x1="{k}" y1="0" x2="{k}" y2="210" class="grid"/>' for k in range(22, 300, 32)) + "".join(f'<line x1="0" y1="{k}" x2="300" y2="{k}" class="grid"/>' for k in range(9, 210, 32))
    return f'<svg class="tv" viewBox="0 0 300 210" role="img" aria-label="top view">{grid}{target}{obj}<text x="6" y="204" class="t">from above, to scale; grid 10 cm</text></svg>'


def waffle(rows, tasks):
    """One square per task, in task order: green passes, red fails."""
    return '<div class="waffle">' + "".join(f'<i class="{"p" if rows[t["id"]]["passed"] is True else "f"}" title="{html.escape(t["text"])}"></i>' for t in tasks) + "</div>"


def card(task, rows, media, sizes, answers):
    m, cols = media[task["id"]], []
    for side, _, _ in SIDES:
        row = rows[side][task["id"]]
        ok = row["passed"] is True
        why = "".join(f"<li>{html.escape(x[0].upper() + x[1:])}.</li>" for x in explain(row, task, sizes))
        cols.append(f'''<div class="col {side}">{top_view(task, answers[side][task["id"]], row)}<div class="verdict"><span class="badge {"ok" if ok else "bad"}">{"PASS" if ok else "FAIL"}</span>
<span class="who">{"Plain Gemma" if side == "base" else "Ours"}</span></div><ul>{why}</ul>
<p class="small">It wrote: {html.escape(wrote(row))}.<br>Arm clip: {html.escape(arm_words(m[side].get("arm")))}.</p></div>''')
    return (f'<div class="card"><p class="task">&ldquo;{html.escape(task["text"])}&rdquo; <span class="id">{task["id"]}</span></p>'
            f'{gauges(task, rows, sizes)}<div class="pair">{"".join(cols)}</div>'
            f'<details open><summary>The arm trying the task in each scene</summary><video src="{m["clip"]}" poster="{m["poster"]}" muted loop playsinline controls preload="none" class="auto"></video></details></div>')


CSS = """
:root { --bg:#f5f4ef; --fg:#18191b; --muted:#5f636a; --line:#dcdbd3; --card:#fff; --ok:#1d7a43; --bad:#b3261e; --base:#8b9099; --ours:#1c68be; --mark:#ffe08a; --markfg:#3a2a00; --tint-ok:#eaf5ee; --tint-bad:#fbeceb; }
@media (prefers-color-scheme: dark) { :root { --bg:#141518; --fg:#ededeb; --muted:#a3a6ad; --line:#32353b; --card:#1d1f24; --ok:#5fcf8a; --bad:#f28b82; --base:#9aa0aa; --ours:#5aa2f0; --mark:#806400; --markfg:#fff3c4; --tint-ok:#17281e; --tint-bad:#2c1a19; } }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--fg); font: 17px/1.55 system-ui, sans-serif; margin: 0 auto; max-width: 1040px; padding: 36px 18px 72px; }
h1 { font-size: 2.1rem; line-height: 1.15; margin: 0 0 10px; letter-spacing: -.01em; text-wrap: balance; }
h2 { font-size: 1.4rem; margin: 56px 0 6px; } h3 { font-size: .85rem; margin: 30px 0 10px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
p { max-width: 70ch; } p.note { color: var(--muted); margin: 4px 0 14px; font-size: .95rem; } p.lead { font-size: 1.1rem; margin: 0 0 6px; }
.hero { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin: 26px 0 8px; }
.stat { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px 20px; }
.stat .big { font-size: 3.2rem; font-weight: 750; line-height: 1; font-variant-numeric: tabular-nums; } .stat .of { font-size: 1.1rem; color: var(--muted); font-weight: 500; }
.stat .label { font-weight: 650; margin-bottom: 8px; } .stat.base .big, .stat.base .label { color: var(--base); } .stat.ours .big, .stat.ours .label { color: var(--ours); }
.track { height: 12px; background: var(--line); border-radius: 6px; margin-top: 12px; overflow: hidden; } .track span { display: block; height: 100%; border-radius: 6px; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 14px 0; padding: 0; list-style: none; counter-reset: s; }
.steps li { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; font-size: .95rem; counter-increment: s; }
.steps li::before { content: counter(s); display: inline-block; width: 22px; height: 22px; line-height: 22px; text-align: center; border-radius: 50%; background: var(--fg); color: var(--bg); font-size: .8rem; font-weight: 700; margin-right: 8px; }
.barrow { display: grid; grid-template-columns: minmax(130px, 270px) 1fr; gap: 14px; align-items: center; margin: 10px 0; }
.bar { display: flex; align-items: center; gap: 8px; height: 18px; margin: 3px 0; }
.fill { display: block; height: 100%; border-radius: 3px; min-width: 2px; } .fill.base { background: var(--base); } .fill.ours { background: var(--ours); } .n { font-variant-numeric: tabular-nums; font-size: .9rem; }
.legend span { display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin: 0 6px 0 16px; vertical-align: -1px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 16px; margin: 0 0 20px; }
.task { margin: 0 0 12px; font-weight: 650; font-size: 1.2rem; max-width: none; } .id { color: var(--muted); font-weight: 400; font-size: .75rem; }
video { width: 100%; height: auto; display: block; border-radius: 8px; background: #000; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; } @media (max-width: 640px) { .pair { grid-template-columns: 1fr; } }
.col { border-radius: 8px; padding: 10px 12px; border: 1px solid var(--line); min-width: 0; }
.verdict { display: flex; align-items: center; gap: 10px; } .who { font-weight: 650; } .col.base .who { color: var(--base); } .col.ours .who { color: var(--ours); }
.badge { display: inline-block; font-weight: 750; font-size: .95rem; padding: 2px 12px; border-radius: 6px; color: #fff; letter-spacing: .03em; } .badge.ok { background: #1d7a43; } .badge.bad { background: #b3261e; }
.col ul { margin: 8px 0 6px; padding-left: 20px; font-size: .95rem; } .small { margin: 0; color: var(--muted); font-size: .85rem; }
pre { white-space: pre-wrap; word-break: break-word; font: .85rem/1.5 ui-monospace, Menlo, monospace; background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 10px; margin: 8px 0; }
.gauges { display: grid; grid-template-columns: minmax(120px, 210px) 1fr; gap: 4px 12px; align-items: center; margin: 4px 0 6px; }
.glabel { font-size: .9rem; font-weight: 600; line-height: 1.25; } .glabel span { font-weight: 400; color: var(--muted); font-size: .8rem; }
.gauges svg { width: 100%; height: auto; display: block; overflow: visible; } .axis { fill: var(--line); } .band { fill: #37a35f; opacity: .28; }
.m.base { fill: var(--base); } .m.ours { fill: var(--ours); } .m.off { stroke: var(--bad); stroke-width: 3; } svg text { font: 13px system-ui, sans-serif; fill: var(--fg); } svg text.offt { fill: var(--bad); font-weight: 700; }
.gkey { font-size: .82rem; color: var(--muted); margin: 0 0 6px; max-width: none; } .k { display: inline-block; width: 12px; height: 12px; margin: 0 5px 0 12px; vertical-align: -1px; }
.k.band { opacity: .45; border-radius: 2px; margin-left: 0; } .k.d { background: var(--base); transform: rotate(45deg) scale(.8); } .k.c { background: var(--ours); border-radius: 50%; }
.tv { width: 100%; height: auto; display: block; background: var(--bg); border: 1px solid var(--line); border-radius: 6px; margin-bottom: 10px; } .tv.none { aspect-ratio: 300 / 210; display: flex; align-items: center; justify-content: center; color: var(--bad); font-weight: 650; }
.grid { stroke: var(--line); stroke-width: 1; } .tgt { fill: #6f9fb3; fill-opacity: .35; stroke: #3f7890; stroke-width: 2; } .obj { fill: #f08c1e; fill-opacity: .85; stroke: #9a5200; stroke-width: 1.5; }
.tgt.bad, .obj.bad { stroke: var(--bad); stroke-width: 3; stroke-dasharray: 5 3; }
details { margin-top: 12px; } summary { cursor: pointer; font-size: .9rem; color: var(--muted); margin-bottom: 8px; }
.waffle { display: grid; grid-template-columns: repeat(26, 1fr); gap: 2px; margin-top: 14px; } .waffle i { aspect-ratio: 1; border-radius: 2px; } .waffle .p { background: #2f9e5b; } .waffle .f { background: #d9534a; opacity: .75; }
mark { background: var(--mark); color: var(--markfg); border-radius: 3px; padding: 0 2px; }
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    out = Path(args.out).expanduser()
    for folder in ("pictures", "clips"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    by_id = {t["id"]: t for t in tasks}
    answers = dict(base={k: v["greedy"] for k, v in json.loads((RESULTS / "hf/o_base.json").read_text())["outputs"].items()}, ours=json.loads((RESULTS / "self_splice_v3u_picks.json").read_text())[OFFICIAL])
    rows = {side: score(tasks, {t["id"]: dict(greedy=answers[side][t["id"]], sampled=[]) for t in tasks}, sizes, args.menagerie) for side in answers}
    passed = {side: sum(r["passed"] is True for r in rows[side].values()) for side in rows}
    order = sorted(by_id, key=lambda k: hashlib.sha256(f"compare_v0:{k}".encode()).hexdigest())
    ruled = {g: [k for k in order if rows["base"][k]["group"] == g][:4] for g in GROUPS}
    worked = next(k for k in order if rows["ours"][k]["passed"] is True and rows["base"][k]["passed"] is not True and rows["base"][k]["stage1"])
    shown = [k for ks in ruled.values() for k in ks] + [k for k in HAND if k not in sum(ruled.values(), [])]
    jobs = [dict(id=k, task=by_id[k], answers={side: answers[side][k] for side in answers}, out=str(out), menagerie=args.menagerie, keep_frames=k in HAND[:3]) for k in shown]
    with ProcessPoolExecutor(6) as pool:
        media = {m["id"]: m for m in pool.map(render_job, jobs)}
    seconds = video([by_id[k] for k in HAND[:3]], rows, media, out, out / "comparison.mp4")
    for file in (out / "clips").glob("*.npy"):
        file.unlink()
    failing = [[sum(k in reasons(r) for r in rows[side].values()) for side, _, _ in SIDES] for k in range(len(REASONS))]
    left, right = spec_diff(answers["base"][worked], answers["ours"][worked])
    w = by_id[worked]
    rule_cards = "".join(f"<h3>{label}</h3>" + "".join(card(by_id[k], rows, media, sizes, answers) for k in ruled[g]) for g, label in GROUPS.items())
    ruled_passed = {side: sum(rows[side][k]["passed"] is True for ks in ruled.values() for k in ks) for side in rows}
    pct = {side: 100 * passed[side] / len(tasks) for side in passed}
    stats = "".join(f'<div class="stat {side}"><div class="label">{label}</div><div class="big">{passed[side]}<span class="of"> of {len(tasks)} tasks pass ({pct[side]:.0f}%)</span></div>'
                    f'{waffle(rows[side], tasks)}</div>'
                    for side, label in (("base", "Plain Gemma, no adapter"), ("ours", "Ours: fine-tuned Gemma with the self-splice")))
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Plain Gemma vs ours</title><style>{CSS}</style></head><body>
<h1>Give a model one sentence. Does it write a robot scene that makes sense?</h1>
<p class="lead">Plain Gemma gets {passed["base"]} of {len(tasks)} scenes right. Our method gets {passed["ours"]}.</p>
<div class="hero">{stats}</div>
<p class="note">Each square is one task: green passes, red fails. Same {len(tasks)} tasks, same order, on both sides. Private draft, local only. Dev tasks only; the test set and the fresh set are not scored.</p>
<h2>See it in 30 seconds</h2>
<p class="note">Same sentence, both models. Left is plain Gemma, right is ours. The same scripted arm tries the task in each scene, then the checker's verdict appears. These three tasks were picked by hand.</p>
<video src="comparison.mp4" poster="pictures/{HAND[0]}.jpg" controls muted playsinline preload="metadata"></video>
<h2>How to read this page</h2>
<ol class="steps">
<li>The model reads a task sentence and writes a few numbers: how big the object and the target are, and where they sit on the table.</li>
<li>A fixed compiler builds that scene in a physics simulator. The model cannot change the robot or the rules.</li>
<li>A fixed checker asks whether the scene is fair and realistic: real-world sizes, the object fits, and it does not start already in place.</li>
<li>PASS or FAIL is that verdict. The arm clip is an illustration and is not part of the score.</li>
</ol>
<p class="note">On each task below, the green bands are the real-world size ranges the checker uses. A model does well when its marks land inside the bands. The small drawings show the table from above, to scale, with anything the checker rejected outlined in red dashes.</p>
<p class="note">About the pictures: the physics and the score use the box. The scene format has one object shape, a box, so every object is a box for the simulator, the arm and the checker.
For reading, the pictures draw a real 3D shape scaled to that box where we have one for the object's name (a rounder plain shape or the box itself where we do not), take colours from colour words in the sentence, and use a close camera. Sizes, positions and verdicts are exactly what the model wrote and the checker decided.</p>
<h2>What goes wrong</h2>
<p class="note">Failed tasks by reason. A task can fail for more than one reason, so the bars add up to more than the failures ({len(tasks) - passed["base"]} for plain Gemma, {len(tasks) - passed["ours"]} for ours).
The simulator check only runs on scenes that pass the earlier checks, and every scene that got that far held together.</p>
<p class="legend"><span style="background:var(--base);margin-left:0"></span>Plain Gemma<span style="background:var(--ours)"></span>Ours</p>
{bars(failing, max(max(p) for p in failing), REASONS)}
<h2>Twelve tasks picked by a fixed rule, not by hand</h2>
<p class="note">The {len(tasks)} dev tasks were put in order of a hash of the task id (SHA-256 of &ldquo;compare_v0:&lt;task id&gt;&rdquo;) and the first four of each group were taken. The outcome played no part.
Of these twelve, plain Gemma passes {ruled_passed["base"]} and ours passes {ruled_passed["ours"]}. Clips play when they scroll into view. An arm can finish the job in a scene the checker rejects as unrealistic.</p>
{rule_cards}
<h2>One worked example: the text each model wrote</h2>
<p class="note">&ldquo;{html.escape(w["text"])}&rdquo; <span class="id">{worked}</span>. The first task in the same hash order where plain Gemma's answer builds a scene but fails and ours passes. Sizes are in metres; values that differ are marked.</p>
<div class="pair">
<div class="col base"><div class="verdict"><span class="badge bad">FAIL</span><span class="who">Plain Gemma wrote</span></div><pre>{left}</pre><p class="small">{html.escape("; ".join(explain(rows["base"][worked], w, sizes)))}.</p></div>
<div class="col ours"><div class="verdict"><span class="badge ok">PASS</span><span class="who">Ours wrote</span></div><pre>{right}</pre><p class="small">Passes every check.</p></div>
</div>
<h2>Four tasks picked by hand</h2>
<p class="note">These four were picked by hand because they show the difference most clearly. They are not a sample. The video at the top uses the first three.</p>
{"".join(card(by_id[k], rows, media, sizes, answers) for k in HAND)}
<script>
const seen = new IntersectionObserver(es => es.forEach(e => e.isIntersecting ? e.target.play().catch(() => {{}}) : e.target.pause()), {{threshold: 0.6}});
document.querySelectorAll('video.auto').forEach(v => seen.observe(v));
</script>
</body></html>
"""
    (out / "index.html").write_text(page)
    index = dict(rule='257 dev tasks in order of the SHA-256 of "compare_v0:<task id>", the first 4 of each bucket; the outcome plays no part', passed=passed, failure_reasons=dict(zip(REASONS, failing)),
                 rule_tasks=ruled, rule_tasks_passed=ruled_passed, worked_example=worked, hand_picked=list(HAND), video_tasks=list(HAND[:3]), video_seconds=round(seconds, 1),
                 media=media)
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    files = sorted(((f.stat().st_size, str(f.relative_to(out))) for f in out.rglob("*") if f.is_file()), reverse=True)
    print(json.dumps(dict(passed=passed, failure_reasons=index["failure_reasons"], video_seconds=index["video_seconds"], files=len(files), bytes=sum(s for s, _ in files), largest=files[:3],
                          arm={f"{k}:{side}": arm_words(m[side].get("arm")) for k, m in media.items() for side, _, _ in SIDES}), indent=1))


if __name__ == "__main__":
    main()
