"""Render video v11 on Modal (v10 with library shapes only in their resting pose, one variant per object on both sides) (looks only; costs money). Scene clips on T4s, cards and walls on CPU, then assembly.

    modal run scenespec/cloud/video_v11_job.py [--clips h1,f6] [--skip-tiles]      # every clip (or only these), then the video and its files
Saved outputs only: the checkout is staged with the result files the shots read; set B, the test set and the fresh
set are never staged. Title card, one take, real next to sim and end card are reused from v7; the colour reel and
multi-object clips from v6; the 6,000 montage from v0.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT, OUT = "/mnt/halo", "/mnt/halo/video_v11"
FLAT = ("video_v7", "video_v8", "video_v9", "video_v10", "video_v11")          # clips written straight into the folder; older versions keep theirs in full/
DATASET = "Chidera123/gemma4-lora-main-files"
GPU_CLIPS, CPU_CLIPS = ("h1", "pr4", "f6", "of8", "g9", "m9", "loop"), ("pf7",)
FIRST = "pr4"          # chooses the worst fits from its recorded runs; f6 reads the choice
# (shot, folder under the volume, clip, start in the clip, seconds or None for all); a negative start counts from the end
SEGMENTS = ((1, "video_v11", "h1", 0, None), (2, "video_v10", "ex2", 0, None), (3, "video_v10", "k_one", 0, None), (3, "video_v7", "o6", 0, None), (4, "video_v10", "k_before", 0, None),
            (4, "video_v11", "pr4", 0, None), (5, "video_v8", "bar4", 0, None), (6, "video_v10", "k_after", 0, None), (6, "video_v11", "f6", 0, None), (7, "video_v11", "pf7", 0, None),
            (8, "video_v11", "of8", 0, None), (9, "video_v11", "g9", 0, None), (9, "video_v7", "r9", 0, 1.5), (9, "video_v11", "m9", 0, None), (10, "video_v7", "e10", 0, None))
SHORT = (("video_v11", "h1", 0, None), ("video_v11", "f6", 0, 16.0), ("video_v11", "pf7", 0, 4.0))          # shot 1, the fix shot, the dev wall
GIFS = (("h1", 0, 5.0), ("loop", 0, 10.0), ("f6", 0, 8.0))
NEEDED = ("results/modal/m_m1_dev.json", "results/hf/o_base.json", "results/modal/m_gate_a.json", "results/base_set_a_rescored.json", "results/modal/m_m1b_base_fewshot.json",
          "results/modal/m_m1b_tuned.json", "results/multi_v1b_base_fewshot_scored.json", "results/multi_v1b_tuned_scored.json", "data/heldout_v2_set_a.jsonl")
NEVER = ("test_v0", "fresh_v0", "heldout_v1", "heldout_v2_set_b", "heldout_rare", "rl_pool")

app = modal.App("render-job")
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([]).apt_install("fonts-dejavu-core", "ffmpeg", "libegl1", "libgl1", "libosmesa6", "libglfw3")
         .run_commands("pip install 'mujoco==3.17.0'").env({"PYTHONPATH": "/checkout", "HF_HOME": f"{MOUNT}/hf"}))
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    staged = Path(tempfile.mkdtemp(prefix="render_v7_")) / "scenespec"
    shutil.copytree(repo / "scenespec", staged, ignore=lambda folder, names: [n for n in names if n in ("results", "__pycache__", "trial", "space", "media") or n.endswith(".pyc") or n.startswith(("sft_", "train_v"))
                                                                              or any(k in n for k in ("test_v0", "fresh_v0", "heldout_v1", "heldout_v2", "heldout_rare", "rl_pool", "broad_v10", "name_pool"))])
    for rel in NEEDED:
        (staged / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(repo / "scenespec" / rel, staged / rel)
    bad = [str(p) for p in staged.rglob("*") if any(k in p.name for k in NEVER)]
    assert not bad, bad
    image = image.add_local_dir(staged, "/checkout/scenespec")
volume = modal.Volume.from_name("halo-runs", version=2)
secret = modal.Secret.from_name("huggingface-secret")


def _clip(job, gl):
    import subprocess      # noqa: PLC0415
    import time      # noqa: PLC0415

    from scenespec.bootstrap import bootstrap_menagerie      # noqa: PLC0415

    start = time.time()
    env = dict(os.environ, MUJOCO_GL=gl, SCENESPEC_MENAGERIE=str(bootstrap_menagerie(tempfile.mkdtemp(prefix="v8_"))["root"]), VIDEO_LIBRARY="scenespec.video.library_hook:shape")
    command = ["python", "-m", "scenespec.video.v10", "clip", "--clip", job["clip"], "--out", OUT, "--tiles", f"{OUT}/tiles", "--version", "11", "--shots", "scenespec/video/shots_v11.json"]
    volume.reload()
    done = subprocess.run(command, cwd="/checkout", env=env, capture_output=True, text=True)
    volume.commit()
    return dict(clip=job["clip"], returncode=done.returncode, seconds=round(time.time() - start, 1), log=(done.stdout + done.stderr)[-2500:])


@app.function(image=image, gpu="T4", memory=8192, volumes={MOUNT: volume}, secrets=[secret], timeout=3000, max_containers=10)
def render_gpu(job: dict) -> dict:
    return _clip(job, "egl")


@app.function(image=image, cpu=4, memory=8192, volumes={MOUNT: volume}, secrets=[secret], timeout=3000, max_containers=4)
def render_cpu(job: dict) -> dict:
    return _clip(job, "osmesa")


@app.function(image=image, cpu=2, memory=6144, volumes={MOUNT: volume}, secrets=[secret], timeout=3000, max_containers=30)
def tiles_chunk(args: tuple) -> int:
    import subprocess      # noqa: PLC0415

    from scenespec.bootstrap import bootstrap_menagerie      # noqa: PLC0415

    k, rows = args
    folder = Path(OUT) / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    plan = Path(tempfile.mkdtemp()) / "rows.json"
    plan.write_text(json.dumps(rows))
    env = dict(os.environ, MUJOCO_GL="osmesa", SCENESPEC_MENAGERIE=str(bootstrap_menagerie(tempfile.mkdtemp(prefix="v11_"))["root"]), VIDEO_LIBRARY="scenespec.video.library_hook:shape")
    volume.reload()
    done = subprocess.run(["python", "-m", "scenespec.video.v10", "tiles", "--rows", str(plan), "--out", str(folder / f"chunk_{k:03d}.npz"), "--version", "11"], cwd="/checkout", env=env, capture_output=True, text=True)
    volume.commit()
    if done.returncode:
        raise RuntimeError((done.stdout + done.stderr)[-1500:])
    return json.loads(done.stdout.strip().splitlines()[-1])["tiles"]


@app.function(image=image, cpu=1, volumes={MOUNT: volume}, timeout=600)
def plan_tiles() -> list:
    import sys      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    from scenespec.video.v4 import tile_rows      # noqa: PLC0415

    rows = []
    for wall in tile_rows({}):
        for r in wall["rows"]:
            for who in ("base", "ours"):
                rows.append(dict(key=f"{wall['name'][:8]}|{r['id']}|{who}", text=r[who], entry=r["ours"], task=r["task"], multi=wall["multi"]))
    return rows


def _seconds(path):
    import subprocess      # noqa: PLC0415

    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout)


@app.function(image=image, cpu=8, memory=16384, volumes={MOUNT: volume}, secrets=[secret], timeout=3000)
def assemble(name: str, upload: bool) -> dict:
    import subprocess      # noqa: PLC0415

    volume.reload()
    out = Path(OUT) / "final"
    out.mkdir(parents=True, exist_ok=True)
    run = lambda *command: subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *command], check=True, cwd=out)      # noqa: E731

    def cut(folder, clip, start, length, target):
        """One segment re-encoded to 1920 x 1080 at 30 frames a second, so every part joins without a jump."""
        src = Path(MOUNT) / folder / ("full" if folder not in FLAT else "") / f"{clip}.mp4"
        total = _seconds(src)
        begin = total + start if start < 0 else start
        length = total - begin if length is None else min(length, total - begin)
        run("-ss", f"{begin:.3f}", "-t", f"{length:.3f}", "-i", str(src), "-vf", "scale=1920:1080:flags=lanczos,fps=30,format=yuv420p", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18", target)
        return begin, length

    def join(parts, target):
        (out / f"{target}.txt").write_text("".join(f"file '{out / p}'\n" for p in parts))
        run("-f", "concat", "-safe", "0", "-i", f"{target}.txt", "-c", "copy", "-movflags", "+faststart", target)

    shot_list, parts, t = [], [], 0.0
    for k, (shot, folder, clip, start, length) in enumerate(SEGMENTS):
        begin, length = cut(folder, clip, start, length, f"seg_{k:02d}.mp4")
        parts.append(f"seg_{k:02d}.mp4")
        info_path = Path(MOUNT) / folder / ("full" if folder not in FLAT else "") / f"{clip}.json"
        info = json.loads(info_path.read_text())
        rows = info["rows"]
        if folder not in FLAT:          # a reused clip cut short keeps the rows of the part shown (its rows are equal shares of it)
            rows = rows[: max(1, -(-round(length * len(rows)) // round(info["seconds"])))] if start >= 0 else rows[-1:]
        for i, row in enumerate(rows):
            row = dict(row)
            if folder in ("video_v7", "video_v8", "video_v9", "video_v10"):
                row["reused"] = f"{folder}/{clip}.mp4 (unchanged)"
            if folder not in FLAT:
                row["start_in_clip"] = begin + i * length / len(rows)
                row = dict(shot=shot, reused=f"{folder}/full/{clip}.mp4, {begin:.1f} s to {begin + length:.1f} s of it", task_id=row.get("task_id"), sentence=row.get("sentence"), model=row.get("model"),
                           shapes=row.get("shapes"), library_matches=row.get("library_matches"), arm=row.get("arm"), rule=row.get("rule"), start_in_clip=row["start_in_clip"])
            inner = row.pop("start_in_clip", 0.0)
            row.pop("reused_start", None)
            if folder in FLAT and not begin <= inner < begin + length:
                continue
            row.pop("vo_gap", None)          # no voiceover in v10
            shot_list.append(dict(clip=clip, start_s=round(t + inner - begin, 2), **row))
        t += length
    join(parts, f"{name}.mp4")
    total = _seconds(out / f"{name}.mp4")
    short = []
    for k, (folder, clip, start, length) in enumerate(SHORT):
        cut(folder, clip, start, length, f"short_{k}.mp4")
        short.append(f"short_{k}.mp4")
    join(short, f"{name}_short.mp4")
    shutil.copy(Path(OUT) / "loop.mp4", out / f"{name}_loop.mp4")
    for clip, start, length in GIFS:
        src = Path(OUT) / f"{clip}.mp4"
        gif = f"{name}_{clip}.gif"
        for fps, width, colours in ((10, 560, 96), (8, 440, 64), (6, 360, 48)):
            run("-ss", str(start), "-t", str(length), "-i", str(src), "-vf", f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors={colours}[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", gif)
            if (out / gif).stat().st_size < 5_000_000:
                break
    run("-i", f"{name}.mp4", "-vf", "fps=1/2,scale=384:216,tile=6x11:padding=4:color=black", "-frames:v", "1", "-q:v", "3", f"{name}_frames.jpg")
    starts = [r["start_s"] for r in shot_list]
    for k, row in enumerate(shot_list):
        row["end_s"] = round(starts[k + 1] if k + 1 < len(starts) else total, 2)
    head = dict(clip="header", delivery_video=True, seconds=round(total, 2), file=f"hf://datasets/{DATASET}/video_v0/{name}.mp4",
                note="v11 is the delivery video. No voiceover and no music: the explanation is on screen. Library shapes only in their resting pose and of the same kind of object, one variant per object on both sides; otherwise the plain box.")
    (out / f"{name}_shot_list.json").write_text(json.dumps([head] + shot_list, indent=1))
    files = [f"{name}.mp4", f"{name}_short.mp4", f"{name}_loop.mp4", f"{name}_frames.jpg", f"{name}_shot_list.json"] + [f"{name}_{c}.gif" for c, _, _ in GIFS]
    if upload:
        from huggingface_hub import HfApi      # noqa: PLC0415

        api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
        for f in files:
            api.upload_file(path_or_fileobj=str(out / f), path_in_repo=f"video_v0/{f}", repo_id=DATASET, repo_type="dataset", commit_message="Video v11")
    volume.commit()
    small = {f: (out / f).read_bytes() for f in files if (out / f).stat().st_size < 12_000_000}
    return dict(seconds=round(total, 2), sizes={f: (out / f).stat().st_size for f in files}, files=small, short_seconds=round(_seconds(out / f"{name}_short.mp4"), 2))


@app.local_entrypoint()
def main(out: str = "scenespec/media/video_v11", name: str = "entry_video_v11", clips: str = "", no_render: bool = False, skip_tiles: bool = False):
    Path(out).mkdir(parents=True, exist_ok=True)
    if not no_render and not skip_tiles:
        rows = plan_tiles.remote()
        chunks = [(k, rows[i: i + 40]) for k, i in enumerate(range(0, len(rows), 40))]
        print(json.dumps(dict(tile_rows=len(rows), chunks=len(chunks), tiles=sum(tiles_chunk.map(chunks)))))
    if not no_render:
        keep = set(clips.split(",")) if clips else None          # --clips: re-render only these; the others are reused from the folder
        first = [dict(clip=FIRST)] if keep is None or FIRST in keep else []
        results = list(render_gpu.map(first))
        assert all(r["returncode"] == 0 for r in results), results
        results += list(render_gpu.map([dict(clip=c) for c in GPU_CLIPS if c != FIRST and (keep is None or c in keep)])) + list(render_cpu.map([dict(clip=c) for c in CPU_CLIPS if keep is None or c in keep]))
        for r in results:
            print(json.dumps({k: (v if k != "log" or r["returncode"] else "") for k, v in r.items()}))
        assert all(r["returncode"] == 0 for r in results), "a clip failed"
    done = assemble.remote(name, True)
    for f, data in done["files"].items():
        (Path(out) / f).write_bytes(data)
    print(json.dumps(dict(name=name, seconds=done["seconds"], short=done["short_seconds"], sizes=done["sizes"], written=sorted(done["files"]))))
