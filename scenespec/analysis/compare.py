"""Comparison page and video: plain Gemma (no adapter) beside the official method (v3u with the self-splice). Made on
this machine from saved dev answers. No model is run, nothing is published, and the look is cosmetic only
(scenespec/analysis/look.py); scenes come from the unchanged compiler and verdicts from the unchanged checker.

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


def render_job(job):
    """One side of one task: a picture and a clip of the arm, or the reason no scene exists."""
    warnings.filterwarnings("ignore")
    out, name = Path(job["out"]), f"{job['id']}_{job['side']}"
    try:
        spec = parse_spec(job["answer"])
    except SpecError as error:
        return dict(id=job["id"], side=job["side"], no_scene=str(error))
    try:
        scene = Scene(spec, job["task"], Path(job["menagerie"]), job["tag"], tuple(job["tag_rgb"]))
    except Exception as error:      # noqa: BLE001 - a spec the compiler refuses still gets a card
        return dict(id=job["id"], side=job["side"], no_scene=f"the compiler refused it: {error}")
    still = scene.still()
    cv2.imwrite(str(out / "pictures" / f"{name}.jpg"), cv2.cvtColor(still, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
    checks, frames = scene.attempt()
    scene.close()
    clip = None
    if frames:
        clip = f"clips/{name}.mp4"
        writer = cv2.VideoWriter(str(out / clip), cv2.VideoWriter_fourcc(*"avc1"), CLIP_FPS, (WIDTH, HEIGHT))
        for frame in [still] * 12 + frames + [frames[-1]] * 30:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        cv2.imwrite(str(out / "pictures" / f"{name}_end.jpg"), cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])
        if job["keep_frames"]:
            np.save(out / "clips" / f"{name}.npy", np.stack([still] + frames))
    return dict(id=job["id"], side=job["side"], picture=f"pictures/{name}.jpg", clip=clip, arm=checks, colour_words=scene.words)


def arm_words(checks):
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
        frames = {side: np.load(out / "clips" / f"{task['id']}_{side}.npy") for side, _, _ in SIDES}
        steps = max(len(f) for f in frames.values())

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
                        d.text((x + 106, 68), arm_words(media[task["id"], side]["arm"])[:48], font=small, fill=(170, 176, 186))
                    else:
                        d.text((x, 50), "the same scripted arm tries the task in the scene it wrote", font=small, fill=(170, 176, 186))
            return text_layer((1280, 150), draw)
        running, verdict = bottom(False), bottom(True)
        for step in [0] * 24 + list(range(steps)) + [steps - 1] * 66:
            panels = np.hstack([frames[side][min(step, len(frames[side]) - 1)] for side, _, _ in SIDES])
            last = step == steps - 1
            writer.write(cv2.cvtColor(np.vstack([header, panels, verdict if last else running]), cv2.COLOR_RGB2BGR))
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


def card(task, rows, media, sizes, note=""):
    cols = []
    for side, label, _ in SIDES:
        row, m = rows[side][task["id"]], media[task["id"], side]
        ok = row["passed"] is True
        why = "; ".join(explain(row, task, sizes))
        head = f'<div class="who {side}">{"Plain Gemma (no adapter)" if side == "base" else "Ours (v3u with the self-splice)"}</div>'
        verdict = f'<p class="verdict"><span class="badge {"ok" if ok else "bad"}">{"PASS" if ok else "FAIL"}</span> {html.escape(why)}</p>'
        if m.get("no_scene"):
            body = (f'<div class="none"><b>No scene.</b> The compiler cannot build this answer: {html.escape(m["no_scene"])}.<br>What it wrote:<pre>{html.escape(rows[side][task["id"]]["output"])}</pre></div>')
        else:
            body = f'<img src="{m["picture"]}" alt="{html.escape(label)} scene" loading="lazy">'
            if m["clip"]:
                body += (f'<p class="arm">Clip: the arm tries the task (the still shows how it ends).</p><video src="{m["clip"]}" poster="{m["picture"][:-4]}_end.jpg" muted loop playsinline controls preload="none"></video>'
                         f'<p class="arm">Arm in this scene: {html.escape(arm_words(m["arm"]))}.</p>')
            else:
                body += f'<p class="arm">No clip: {html.escape(arm_words(m["arm"]))}.</p>'
        cols.append(f'<div class="col">{head}{body}{verdict}</div>')
    return (f'<div class="card"><p class="task">&ldquo;{html.escape(task["text"])}&rdquo; <span class="id">{task["id"]}{note}</span> '
            f'<button class="play" type="button">Play both clips</button></p><div class="pair">{"".join(cols)}</div></div>')


CSS = """
:root { --bg:#f6f6f2; --fg:#1b1c1e; --muted:#62656b; --line:#d8d8d0; --card:#fff; --ok:#1d7a43; --bad:#b3261e; --base:#8b9099; --ours:#1c68be; --mark:#ffe08a; --markfg:#3a2a00; }
@media (prefers-color-scheme: dark) { :root { --bg:#15161a; --fg:#ececea; --muted:#a2a5ab; --line:#33363c; --card:#1e2025; --ok:#5fcf8a; --bad:#f28b82; --base:#9aa0aa; --ours:#5aa2f0; --mark:#806400; --markfg:#fff3c4; } }
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--fg); font: 16px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1120px; padding: 28px 16px 60px; }
h1 { font-size: 1.7rem; margin: 0 0 6px; } h2 { font-size: 1.25rem; margin: 40px 0 8px; padding-bottom: 4px; border-bottom: 1px solid var(--line); } h3 { font-size: 1rem; margin: 22px 0 8px; color: var(--muted); }
p.note { color: var(--muted); margin: 4px 0 10px; max-width: 78ch; }
.barrow { display: grid; grid-template-columns: minmax(120px, 250px) 1fr; gap: 12px; align-items: center; margin: 8px 0; }
.barlabel { font-size: .95rem; } .bar { display: flex; align-items: center; gap: 8px; height: 20px; margin: 2px 0; }
.fill { display: block; height: 100%; border-radius: 3px; min-width: 2px; } .fill.base { background: var(--base); } .fill.ours { background: var(--ours); } .n { font-variant-numeric: tabular-nums; font-size: .9rem; }
.score .bar { height: 34px; } .score .n { font-size: 1.3rem; font-weight: 700; }
.legend span { display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin: 0 5px 0 14px; vertical-align: -1px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px; margin: 0 0 16px; }
.task { margin: 0 0 10px; font-weight: 650; font-size: 1.05rem; } .id { color: var(--muted); font-weight: 400; font-size: .8rem; }
.play { float: right; font: inherit; font-size: .85rem; padding: 3px 10px; border: 1px solid var(--line); border-radius: 6px; background: transparent; color: var(--fg); cursor: pointer; }
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; }
.who { font-weight: 650; font-size: .9rem; margin-bottom: 6px; } .who.base { color: var(--base); } .who.ours { color: var(--ours); }
img, video { width: 100%; height: auto; display: block; border-radius: 6px; background: #000; margin-bottom: 6px; }
.none { border: 1px dashed var(--bad); border-radius: 6px; padding: 12px; font-size: .92rem; min-height: 200px; }
pre { white-space: pre-wrap; word-break: break-word; font: .82rem/1.45 ui-monospace, Menlo, monospace; background: var(--bg); border: 1px solid var(--line); border-radius: 6px; padding: 10px; margin: 8px 0 0; }
.verdict { margin: 6px 0 0; font-size: .93rem; } .arm { margin: 0; color: var(--muted); font-size: .88rem; }
.badge { display: inline-block; font-weight: 700; font-size: .78rem; padding: 1px 8px; border-radius: 5px; color: #fff; } .badge.ok { background: #1d7a43; } .badge.bad { background: #b3261e; }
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
    jobs = [dict(id=k, side=side, task=by_id[k], answer=answers[side][k], tag=label, tag_rgb=rgb, out=str(out), menagerie=args.menagerie, keep_frames=k in HAND[:3]) for k in shown for side, label, rgb in SIDES]
    with ProcessPoolExecutor(6) as pool:
        media = {(m["id"], m["side"]): m for m in pool.map(render_job, jobs)}
    seconds = video([by_id[k] for k in HAND[:3]], rows, media, out, out / "comparison.mp4")
    for file in (out / "clips").glob("*.npy"):
        file.unlink()
    failing = [[sum(k in reasons(r) for r in rows[side].values()) for side, _, _ in SIDES] for k in range(len(REASONS))]
    left, right = spec_diff(answers["base"][worked], answers["ours"][worked])
    w = by_id[worked]
    rule_cards = "".join(f"<h3>{label}</h3>" + "".join(card(by_id[k], rows, media, sizes) for k in ruled[g]) for g, label in GROUPS.items())
    ruled_passed = {side: sum(rows[side][k]["passed"] is True for ks in ruled.values() for k in ks) for side in rows}
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Plain Gemma vs ours</title><style>{CSS}</style></head><body>
<h1>One sentence in, one robot scene out: plain Gemma beside our method</h1>
<p class="note">A model reads a robot task such as &ldquo;put the spoon in the mug&rdquo; and writes a short description of a scene: how big the object and the target are and where they sit.
A fixed compiler builds that scene in a physics simulator and a fixed checker decides whether it is a fair, realistic version of the task.
Left is plain Gemma with no adapter. Right is our official method: fine-tuned Gemma (v3u) with the self-splice.</p>
<p class="note">Private draft, local only. Dev tasks only; the test set and the fresh set are not scored. One answer per task, checker stages 1 to 3.
The pictures are restyled for reading (brighter light, closer camera, colours from the colour words in the sentence); the scenes and verdicts are untouched.</p>
<h2>Score on the {len(tasks)} dev tasks</h2>
<div class="score">{"".join(f'<div class="barrow"><div class="barlabel">{label}</div><div class="bar"><span class="fill {side}" style="width:{100 * passed[side] / len(tasks):.1f}%"></span><span class="n">{passed[side]}</span></div></div>' for side, label, _ in SIDES)}</div>
<p class="note">Tasks passed out of {len(tasks)}: plain Gemma {passed["base"]} ({100 * passed["base"] / len(tasks):.1f}%), ours {passed["ours"]} ({100 * passed["ours"] / len(tasks):.1f}%).</p>
<h2>What goes wrong</h2>
<p class="note">Failed tasks by reason. A task can fail for more than one reason, so the bars add up to more than the failures
({len(tasks) - passed["base"]} for plain Gemma, {len(tasks) - passed["ours"]} for ours).
The simulator check only runs on scenes that pass the earlier checks, and every scene that got that far held together.</p>
<p class="legend"><span style="background:var(--base);margin-left:0"></span>Plain Gemma<span style="background:var(--ours)"></span>Ours</p>
{bars(failing, max(max(p) for p in failing), REASONS)}
<h2>Twelve tasks picked by a fixed rule, not by hand</h2>
<p class="note">The {len(tasks)} dev tasks were put in order of a hash of the task id (SHA-256 of &ldquo;compare_v0:&lt;task id&gt;&rdquo;) and the first four of each bucket were taken. The outcome played no part.
Of these twelve, plain Gemma passes {ruled_passed["base"]} and ours passes {ruled_passed["ours"]}.
PASS and FAIL are the checker's verdict on the scene. The clip shows the same scripted arm trying the task in that scene; it is an illustration and not part of the score, so an arm can finish the job in a scene the checker rejects as unrealistic.</p>
{rule_cards}
<h2>One worked example</h2>
<p class="note">&ldquo;{html.escape(w["text"])}&rdquo; <span class="id">{worked}</span>. The first task in the same hash order where plain Gemma's answer builds a scene but fails and ours passes. Sizes are in metres; values that differ are marked.</p>
<div class="pair">
<div class="col"><div class="who base">Plain Gemma wrote</div><pre>{left}</pre><p class="verdict"><span class="badge bad">FAIL</span> {html.escape("; ".join(explain(rows["base"][worked], w, sizes)))}</p></div>
<div class="col"><div class="who ours">Ours wrote</div><pre>{right}</pre><p class="verdict"><span class="badge ok">PASS</span> passes every check</p></div>
</div>
<h2>Four tasks picked by hand</h2>
<p class="note">These four were picked by hand because they show the difference most clearly. They are not a sample. The video uses the first three.</p>
{"".join(card(by_id[k], rows, media, sizes) for k in HAND)}
<h2>Video</h2>
<p class="note">Three of the hand-picked tasks, both arms moving at once, about {seconds:.0f} seconds.</p>
<video src="comparison.mp4" controls muted playsinline preload="metadata"></video>
<script>
document.querySelectorAll('.play').forEach(b => b.addEventListener('click', () => {{
  b.closest('.card').querySelectorAll('video').forEach(v => {{ v.currentTime = 0; v.play(); }});
}}));
</script>
</body></html>
"""
    (out / "index.html").write_text(page)
    index = dict(rule='257 dev tasks in order of the SHA-256 of "compare_v0:<task id>", the first 4 of each bucket; the outcome plays no part', passed=passed, failure_reasons=dict(zip(REASONS, failing)),
                 rule_tasks=ruled, rule_tasks_passed=ruled_passed, worked_example=worked, hand_picked=list(HAND), video_tasks=list(HAND[:3]), video_seconds=round(seconds, 1),
                 media={f"{k}:{side}": {x: v for x, v in m.items() if x not in ("id", "side")} for (k, side), m in media.items()})
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    files = sorted(((f.stat().st_size, str(f.relative_to(out))) for f in out.rglob("*") if f.is_file()), reverse=True)
    print(json.dumps(dict(passed=passed, failure_reasons=index["failure_reasons"], video_seconds=index["video_seconds"], files=len(files), bytes=sum(s for s, _ in files), largest=files[:3],
                          arm={f"{k}:{side}": arm_words(m["arm"]) if "arm" in m else "no scene" for (k, side), m in media.items()}), indent=1))


if __name__ == "__main__":
    main()
