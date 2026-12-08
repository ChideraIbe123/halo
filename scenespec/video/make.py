"""The entry video, clip by clip. Every scene shown is a saved answer of the model named on screen.

    python -m scenespec.video.make select --out scenespec/video/shots_v0.json           # choose the scenes by the stated rules (needs MuJoCo)
    python -m scenespec.video.make clip --shots <shots.json> --clip s1a --out <folder> [--scale 0.5] [--seconds 15]
Clips: s1a s1b s1c (three tasks), s2a s2b (base Gemma beside ours), s3 (multi-object), s4 (grid and montage),
s5 (real next to sim), s6 (end card). Each clip is written as raw frames to ffmpeg when it is on the PATH; a still
every two seconds is always kept for the frame sheet.
"""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scenespec.video import stage
from scenespec.video.stage import FPS, H, REC_DT, W

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "scenespec" / "results"
ENTRY, BASE, SCALE_MODEL = "Gemma 4 26B + our adapter", "base Gemma 4 26B", "Gemma 4 26B + earlier adapter (v11)"
BLUE, GREY, RED, GREEN, DARK = (26, 115, 232), (95, 99, 104), (197, 34, 31), (24, 128, 56), (32, 33, 36)
CLIPS = ("s1a", "s1b", "s1c", "s2a", "s2b", "s3", "s4", "s5", "s6")


class Sink:
    """Frames of one clip: to ffmpeg (H.264) when it is installed, and one still every two seconds."""

    def __init__(self, path, width, height):
        self.path, self.count, self.stills, self.size = Path(path), 0, [], (width, height)
        self.pipe = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                      "-preset", "medium", "-crf", "18", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE) if shutil.which("ffmpeg") and os.environ.get("VIDEO_NO_FFMPEG") != "1" else None

    def add(self, frame):
        if self.count % (2 * FPS) == FPS:
            self.stills.append(np.asarray(Image.fromarray(frame).resize((384, 216))))
        if self.pipe:
            self.pipe.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.count += 1

    def close(self):
        if self.pipe:
            self.pipe.stdin.close()
            self.pipe.wait()
        np.save(self.path.with_suffix(".stills.npy"), np.array(self.stills))
        return dict(frames=self.count, seconds=round(self.count / FPS, 2))


def results_of(block):
    rows = block["results"]
    return rows if isinstance(rows, dict) else {r["id"]: r for r in rows}


def first_failed(reason):
    return reason.split(":", 1)[1].split(",")[0].split("=")[0] if ":" in reason else reason


def select(args):
    """Choose every scene of the video by rule, from saved answers, and write them with their specs."""
    from scenespec.multi.spec import parse_spec as parse_v1      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    men = args.menagerie
    tasks = {t["id"]: t for t in (json.loads(line) for line in (REPO / "scenespec/data/dev_v0_plus_dev2_v0.jsonl").read_text().splitlines() if line.strip())}
    entry = json.loads((RESULTS / "modal/m_m1_dev.json").read_text())["donor_vote"]
    base = json.loads((RESULTS / "hf/o_base.json").read_text())
    ours, theirs = results_of(entry), results_of(base)
    answer = lambda k: entry["donor_vote_outputs"][k]["greedy"]      # noqa: E731
    out = dict(note="Scenes of the entry video, chosen by the rules in `rules`, from saved answers only.", rules={}, clips={})
    # shot 1: candidates in id order: the entry passes stages 1 to 3 and the scripted arm succeeds; the first three with different object names are used (with a library shape when the renderer finds one)
    out["rules"]["shot 1"] = "dev tasks in id order where the entry's answer (adapter with the donor vote) passes stages 1 to 3 and the scripted arm succeeds; the first three with different object names and not all the same relation; at render time a candidate with a real shape on file goes first"
    candidates, names = [], set()
    for k in sorted(tasks):
        if len(candidates) == 14:
            break
        if not ours[k]["passed"] or tasks[k]["object_name"] in names:
            continue
        scene = stage.Scene(parse_spec(answer(k)), tasks[k], men)
        _, checks = scene.attempt()
        if all(checks.values()):
            names.add(tasks[k]["object_name"])
            candidates.append(dict(id=k, task=tasks[k], spec=answer(k), model=ENTRY, source="scenespec/results/modal/m_m1_dev.json (donor_vote_outputs)", repo_shape=bool(scene.shapes)))
    out["clips"]["shot1_candidates"] = candidates
    # shot 2: base fails a named check, the entry passes
    out["rules"]["shot 2"] = "dev tasks in id order where base Gemma's answer is readable (stage 1 passes), compiles, and fails a stage 2 or stage 3 check, and the entry's answer passes stages 1 to 3 with the arm succeeding; the first such task, then the next whose first failed check has another name"
    cases, seen = [], set()
    for k in sorted(tasks):
        if len(cases) == 2:
            break
        b = theirs[k]
        if not b["stage1"] or b["passed"] or not ours[k]["passed"] or not b["reason"].startswith(("stage2", "stage3")) or first_failed(b["reason"]) in seen:
            continue
        try:
            left = stage.Scene(parse_spec(base["outputs"][k]["greedy"]), tasks[k], men)
        except (SpecError, ValueError, Exception):      # noqa: BLE001 - a scene the compiler refuses cannot be shown
            continue
        right = stage.Scene(parse_spec(answer(k)), tasks[k], men)
        if not all(right.attempt()[1].values()):
            continue
        seen.add(first_failed(b["reason"]))
        cases.append(dict(id=k, task=tasks[k], base_spec=base["outputs"][k]["greedy"], spec=answer(k), failed_check=first_failed(b["reason"]), base_reason=b["reason"], base_arm=left.attempt()[1],
                          base_source="scenespec/results/hf/o_base.json", source="scenespec/results/modal/m_m1_dev.json (donor_vote_outputs)"))
    out["clips"]["shot2"] = cases
    # shot 3: multi-object
    out["rules"]["shot 3"] = "second multi-object test, items in id order: the first clutter item with 4 objects whose answer by the adapter passes stages 1 to 3 and stage 4"
    items = [json.loads(line) for line in (REPO / "scenespec/multi/data/test_multi_v1b.jsonl").read_text().splitlines() if line.strip()]
    scored = json.loads((RESULTS / "multi_v1b_tuned_scored.json").read_text())["results"]
    answers = json.loads((RESULTS / "modal/m_m1b_tuned.json").read_text())["outputs"]
    item = next(t for t in items if t["kind"] == "clutter" and len(t["contract"]["objects"]) == 4 and scored[t["id"]]["stage4"] is True)
    parse_v1(answers[item["id"]]["greedy"])
    out["clips"]["shot3"] = dict(id=item["id"], task=item, spec=answers[item["id"]]["greedy"], model=ENTRY, source="scenespec/results/modal/m_m1b_tuned.json")
    # shot 4: 24 scale-run scenes
    out["rules"]["shot 4"] = "the scale run's scenes (6,000 sentences answered by the v11 seed 0 adapter with the fast donors) in file order: the first 24 that are verified, pass stage 4 and have different object names"
    grid, names = [], set()
    for line in Path(args.scenes).read_text().splitlines():
        r = json.loads(line)
        if len(grid) == 24:
            break
        if r.get("verified") and r.get("stage4") is True and r["object_name"] not in names:
            names.add(r["object_name"])
            grid.append(dict(id=r["id"], task=dict(text=r["task"], object_name=r["object_name"], contract=dict(object=r["object"], target=r["target"], relation=r["relation"])), spec=r["spec"]))
    out["clips"]["shot4"] = dict(scenes=grid, model=SCALE_MODEL, source="scale run scenes.jsonl (private dataset repo, scenes_v0/)", numbers=json.loads((RESULTS / "scenes_at_scale_v0.json").read_text()).get("passed"))
    # shot 5: real next to sim
    out["rules"]["shot 5"] = "the demo's real next to sim pairs whose scene is a scale-run scene: the first 4; left a frame of the public lerobot/droid_100 sample, right the scale-run scene for the same sentence"
    by_id = {json.loads(line)["id"]: json.loads(line) for line in Path(args.scenes).read_text().splitlines()}
    pairs = []
    for p in json.loads((Path(args.pairs) / "pairs.json").read_text()):
        r = by_id.get(p["scene_id"])
        if r and len(pairs) < 4:
            pairs.append(dict(episode=p["episode"], sentence=p["sentence"], real=p["real"], id=r["id"], task=dict(text=r["task"], object_name=r["object_name"], contract=dict(object=r["object"], target=r["target"], relation=r["relation"])), spec=r["spec"]))
    out["clips"]["shot5"] = dict(pairs=pairs, model=SCALE_MODEL)
    out["clips"]["shot6"] = dict(lines=[["dev", "220 of 257", "base Gemma 75"], ["held-out object names", "168 of 210", "base Gemma 59"], ["multi-object", "155 of 300", "base Gemma with examples 14"],
                                        ["6,000 scenes", "97 percent pass", "about 0.24 cents each"]], sources="competition/submission.yaml, competition/writeup_material (13_entry_now, 11_multi_object, 5_scale_run)")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(shot1_candidates=[(c["id"], c["task"]["text"], c["repo_shape"]) for c in candidates], shot2=[(c["id"], c["failed_check"], c["task"]["text"], c["base_arm"]) for c in cases],
                          shot3=(item["id"], item["text"]), shot4=len(grid), shot5=[(p["episode"], p["sentence"]) for p in pairs]), indent=1))


CLOSE_DISTANCE = 0.62          # shot 1 (v3): the camera sits this far from the point it follows


def close_lookat(scene, share):
    """Where the close camera looks: at the object while the arm picks it, then easing over to the target."""
    (ox, oy), (tx, ty) = scene.spec.object.xy_m, scene.spec.target.xy_m
    a = min(1.0, max(0.0, (share - 0.35) / 0.3))          # the first third of the attempt is the pick
    a = a * a * (3 - 2 * a)
    return (ox + (tx - ox) * a, oy + (ty - oy) * a, 0.06)


def play_single(sink, scene, sentence, model_name, colour, scale, seconds_play, limit=None, note="", close=False):
    """Typed sentence on an empty table, the target and the object drop in, then the arm does the task. With `close`
    the camera is near the object during the pick and follows it to the target."""
    w, h = round(W * scale), round(H * scale)
    states, checks = scene.attempt()
    player = stage.Player(scene, w, h)
    type_s, build_s, hold_s = 1.6, 1.3, 0.4
    total = type_s + build_s + seconds_play + hold_s
    tags = [(model_name, colour, "left", 0)] + ([(note, GREY, "left", 1)] if note else [])
    frames = round((limit or total) * FPS)
    for f in range(frames):
        t = f / FPS
        azimuth = 152 - 14 * t / total
        if t < type_s + build_s:
            lift = dict(target=stage.drop(t, type_s), objects=stage.drop(t, type_s + 0.6))
            image = player.frame(states[0], azimuth, lift=lift, **(dict(distance=CLOSE_DISTANCE + 0.25 * (1 - t / (type_s + build_s)), lookat=close_lookat(scene, 0.0)) if close else {}))
        else:
            share = (t - type_s - build_s) / seconds_play
            k = min(len(states) - 1, int(share * (len(states) - 1)))
            image = player.frame(states[k], azimuth, **(dict(distance=CLOSE_DISTANCE, lookat=close_lookat(scene, share)) if close else {}))
        sink.add(stage.caption(image, sentence, typed=min(1.0, t / (type_s - 0.3)), tags=tags, scale=scale))
    player.close()
    return checks


def clip_s1(sink, shots, which, scale, limit, library_first):
    if "shot1_v3" in shots["clips"]:          # v3: the three tasks fixed by the participant's rule, close camera
        c = shots["clips"]["shot1_v3"]["tasks"][which]
        from scenespec.spec import parse_spec      # noqa: PLC0415

        scene = stage.Scene(parse_spec(c["spec"]), c["task"], os.environ["SCENESPEC_MENAGERIE"])
        checks = play_single(sink, scene, c["task"]["text"], ENTRY, BLUE, scale, 5.2, limit, close=True)
        return [dict(shot=1, task_id=c["id"], sentence=c["task"]["text"], model=ENTRY + " (donor vote)", layout_sampler=False, source=c["source"], shapes=scene.shapes, arm=checks,
                     rule=shots["clips"]["shot1_v3"]["rule"])]
    chosen, relations = [], set()
    pool = shots["clips"]["shot1_candidates"]
    ranked = sorted(pool, key=lambda c: (not library_first(c), pool.index(c)))
    for c in ranked:          # a candidate with a real shape first; not all three the same relation
        if len(chosen) == 3:
            break
        if len(chosen) == 2 and len(relations | {c["task"]["contract"]["relation"]}) == 1 and any(x["task"]["contract"]["relation"] != c["task"]["contract"]["relation"] for x in ranked):
            continue
        chosen.append(c)
        relations.add(c["task"]["contract"]["relation"])
    c = chosen[which]
    from scenespec.spec import parse_spec      # noqa: PLC0415

    scene = stage.Scene(parse_spec(c["spec"]), c["task"], os.environ["SCENESPEC_MENAGERIE"])
    checks = play_single(sink, scene, c["task"]["text"], ENTRY, BLUE, scale, 5.2, limit)
    return [dict(shot=1, task_id=c["id"], sentence=c["task"]["text"], model=ENTRY + " (donor vote)", layout_sampler=False, source=c["source"], shapes=scene.shapes, arm=checks)]


def clip_s2(sink, shots, which, scale):
    from scenespec.spec import parse_spec      # noqa: PLC0415

    c = shots["clips"]["shot2"][which]
    men = os.environ["SCENESPEC_MENAGERIE"]
    w, h = round(W * scale) // 2, round(H * scale)
    sides = []
    for spec in (c["base_spec"], c["spec"]):
        scene = stage.Scene(parse_spec(spec), c["task"], men)
        states, checks = scene.attempt()
        if len(states) < 50:          # the arm has no path in this scene: let the physics settle instead
            states = scene.settle(4.0)
        sides.append((scene, stage.Player(scene, w, h), states, checks))
    type_s, play_s, hold_s = 1.4, 5.6, 1.0
    for f in range(round((type_s + play_s + hold_s) * FPS)):
        t = f / FPS
        halves = []
        for (scene, player, states, _), name, colour in zip(sides, (BASE, ENTRY), (GREY, BLUE)):
            k = 0 if t < type_s else min(len(states) - 1, int((t - type_s) / play_s * (len(states) - 1)))
            tags = [(name, colour, "left", 0)]
            if t >= type_s:
                tags.append((f"fails check: {c['failed_check']}", RED, "left", 1) if name == BASE else ("passes stages 1 to 3", GREEN, "left", 1))
            halves.append(stage.caption(player.frame(states[k], 150 - 8 * t / 8, distance=1.35), tags=tags, scale=scale))
        frame = np.concatenate(halves, 1)
        frame[:, w - 2: w + 2] = 255
        sink.add(stage.caption(frame, c["task"]["text"], typed=min(1.0, t / (type_s - 0.3)), scale=scale))
    for _, player, _, _ in sides:
        player.close()
    return [dict(shot=2, task_id=c["id"], sentence=c["task"]["text"], model=f"left: {BASE} (plain prompt), right: {ENTRY} (donor vote)", layout_sampler=False, source=f"{c['base_source']}; {c['source']}",
                 failed_check=c["failed_check"], base_reason=c["base_reason"], arm=dict(base=sides[0][3], ours=sides[1][3]))]


def clip_s3(sink, shots, scale):
    from scenespec.multi.spec import parse_spec      # noqa: PLC0415

    c = shots["clips"]["shot3"]
    scene = stage.Scene(parse_spec(c["spec"]), c["task"], os.environ["SCENESPEC_MENAGERIE"], multi=True)
    checks = play_single(sink, scene, c["task"]["text"], ENTRY, BLUE, scale, 8.5)
    return [dict(shot=3, task_id=c["id"], sentence=c["task"]["text"], model=ENTRY + " (multi-object format, plain prompt)", layout_sampler=False, source=c["source"], shapes=scene.shapes, arm=checks)]


def clip_s4(sink, shots, scale, montage):
    from scenespec.spec import parse_spec      # noqa: PLC0415

    c = shots["clips"]["shot4"]
    men, cols, rows = os.environ["SCENESPEC_MENAGERIE"], 6, 4
    w, h = round(W * scale), round(H * scale)
    tw, th = w // cols, h // rows
    tiles = []
    for s in c["scenes"]:
        scene = stage.Scene(parse_spec(s["spec"]), s["task"], men)
        tiles.append((stage.Player(scene, tw, th), scene.attempt()[0]))
    play_s, pull_s, hold_s = 5.0, 2.5, 2.5
    wall = np.asarray(Image.open(montage).convert("RGB").resize((w, h)))
    numbers = [("6,000 scenes", DARK, "left", 0), ("5,826 pass every check (97 percent)", DARK, "left", 1), (SCALE_MODEL, GREY, "left", 2)]
    last = None
    for f in range(round((play_s + pull_s + hold_s) * FPS)):
        t = f / FPS
        if t < play_s + pull_s:
            grid = np.zeros((h, w, 3), np.uint8)
            for i, (player, states) in enumerate(tiles):
                k = min(len(states) - 1, int(min(t, play_s) / play_s * (len(states) - 1)))
                grid[(i // cols) * th: (i // cols + 1) * th, (i % cols) * tw: (i % cols + 1) * tw] = player.frame(states[k], 150, distance=1.3)
            last = grid
        frame = last
        if t >= play_s:          # pull back: the grid shrinks into the montage of scale-run scenes
            x = stage.ease((t - play_s) / pull_s)
            size = (max(2, round(w * (1 - 0.82 * x))), max(2, round(h * (1 - 0.82 * x))))
            small = np.asarray(Image.fromarray(last).resize(size))
            frame = (wall * x + 255 * (1 - x)).astype(np.uint8)
            top, left = (h - size[1]) // 2, (w - size[0]) // 2
            frame[top: top + size[1], left: left + size[0]] = (small * (1 - x) + frame[top: top + size[1], left: left + size[0]] * x).astype(np.uint8)
        sink.add(stage.caption(frame, tags=numbers if t >= play_s + 0.6 * pull_s else [(SCALE_MODEL, GREY, "left", 0)], scale=scale))
    for player, _ in tiles:
        player.close()
    return [dict(shot=4, task_id=s["id"], sentence=s["task"]["text"], model=SCALE_MODEL + ", fast donors (scale run)", layout_sampler=False, source=c["source"]) for s in c["scenes"]]


def clip_s5(sink, shots, scale, pairs_folder):
    from scenespec.spec import parse_spec      # noqa: PLC0415

    c = shots["clips"]["shot5"]
    w, h = round(W * scale), round(H * scale)
    out = []
    for p in c["pairs"]:
        scene = stage.Scene(parse_spec(p["spec"]), p["task"], os.environ["SCENESPEC_MENAGERIE"])
        player = stage.Player(scene, w // 2, h)
        states = scene.settle(0.1)
        real = Image.open(Path(pairs_folder) / p["real"]).convert("RGB")
        fit = min((w // 2) / real.width, h / real.height)
        real = np.asarray(real.resize((round(real.width * fit), round(real.height * fit))))
        left = np.full((h, w // 2, 3), 24, np.uint8)
        top, x0 = (h - real.shape[0]) // 2, (w // 2 - real.shape[1]) // 2
        left[top: top + real.shape[0], x0: x0 + real.shape[1]] = real
        left = stage.caption(left, tags=[(f"DROID episode {p['episode']}", GREY, "left", 0)], scale=scale)
        for f in range(round(2.3 * FPS)):
            right = stage.caption(player.frame(states[0], 150 - 6 * f / (2.3 * FPS), distance=1.3), tags=[(SCALE_MODEL, GREY, "left", 0)], scale=scale)
            frame = np.concatenate([left, right], 1)
            frame[:, w // 2 - 2: w // 2 + 2] = 255
            sink.add(stage.caption(frame, p["sentence"], scale=scale))
        player.close()
        out.append(dict(shot=5, task_id=p["id"], sentence=p["sentence"], model=f"left: a frame of DROID episode {p['episode']} (lerobot/droid_100); right: {SCALE_MODEL}, fast donors (scale run)", layout_sampler=False, source="scale run scenes.jsonl"))
    return out


def clip_s6(sink, shots, scale):
    w, h = round(W * scale), round(H * scale)
    card = Image.new("RGB", (w, h), (18, 20, 24))
    draw = ImageDraw.Draw(card)
    big, mid, small = stage.font(round(92 * scale), bold=True), stage.font(round(44 * scale)), stage.font(round(40 * scale))
    for k, (label, value, other) in enumerate(shots["clips"]["shot6"]["lines"]):
        y = round((110 + 220 * k) * scale)
        draw.text((round(180 * scale), y + round(30 * scale)), label, font=mid, fill=(189, 193, 198))
        draw.text((round(760 * scale), y), value, font=big, fill=(255, 255, 255))
        draw.text((round(760 * scale), y + round(110 * scale)), other, font=small, fill=(154, 160, 166))          # under the number, so a long note stays inside the frame
    frame = np.asarray(card)
    for _ in range(round(6.0 * FPS)):
        sink.add(frame)
    return [dict(shot=6, task_id="", sentence="", model="numbers from competition/submission.yaml and competition/writeup_material", layout_sampler=False, source=shots["clips"]["shot6"]["sources"])]


def use_library():
    """Switch on the object library when VIDEO_LIBRARY names it as "module:function" (see scenespec/video/library_hook.py)."""
    name = os.environ.get("VIDEO_LIBRARY", "")
    if name:
        import importlib      # noqa: PLC0415

        module, _, function = name.partition(":")
        stage.LIBRARY = getattr(importlib.import_module(module), function)


def clip(args):
    use_library()
    shots = json.loads(Path(args.shots).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scale = args.scale
    wide = args.clip.startswith(("s2", "s5"))
    width, height = (2 * (round(W * scale) // 2), round(H * scale)) if wide else (round(W * scale), round(H * scale))
    sink = Sink(out / f"{args.clip}.mp4", width, height)
    from scenespec.spec import parse_spec      # noqa: PLC0415
    has_library = (lambda c: stage.LIBRARY(c["task"]["contract"]["object"], sorted(parse_spec(c["spec"]).object.size_m, reverse=True)) is not None) if stage.LIBRARY else (lambda c: c["repo_shape"])          # the scene's own box
    if args.clip in ("s1a", "s1b", "s1c"):
        rows = clip_s1(sink, shots, "abc".index(args.clip[2]), scale, args.seconds or None, has_library)
    elif args.clip in ("s2a", "s2b"):
        rows = clip_s2(sink, shots, "ab".index(args.clip[2]), scale)
    elif args.clip == "s3":
        rows = clip_s3(sink, shots, scale)
    elif args.clip == "s4":
        rows = clip_s4(sink, shots, scale, args.montage)
    elif args.clip == "s5":
        rows = clip_s5(sink, shots, scale, args.pairs)
    else:
        rows = clip_s6(sink, shots, scale)
    info = sink.close()
    (out / f"{args.clip}.json").write_text(json.dumps(dict(clip=args.clip, **info, rows=rows), indent=1) + "\n")
    print(json.dumps(dict(clip=args.clip, **info, rows=len(rows))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("select", "clip"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots")
    ap.add_argument("--clip", choices=CLIPS)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="cut a shot 1 clip after this many seconds (the test render)")
    ap.add_argument("--scenes", help="the scale run's scenes.jsonl")
    ap.add_argument("--pairs", help="folder with pairs.json and pairs/")
    ap.add_argument("--montage", default=str(REPO / "scenespec/media/scenes_v0_montage.jpg"))
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    select(args) if args.step == "select" else clip(args)


if __name__ == "__main__":
    main()
