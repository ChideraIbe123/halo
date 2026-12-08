"""Render video v4 on Modal (looks only; costs money). Wall tiles and the wall and end card on CPU; scene clips on T4s.

    modal run scenespec/cloud/video_v4_job.py --mode preview      # tiles, shot 1, one reel cut, one wall frame (stills to --out)
    modal run scenespec/cloud/video_v4_job.py --mode full         # every clip, then the video, the short cut, GIFs, frame sheet, shot list
Saved outputs only: the checkout is staged with the result files the shots read; set B, the test set and the fresh
set are never staged.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT, OUT = "/mnt/halo", "/mnt/halo/video_v4"
DATASET = "Chidera123/gemma4-lora-main-files"
GPU_CLIPS, CPU_CLIPS = ("p1", "p2a", "p2b", "p2c", "p3", "p5"), ("p4a", "p4b", "p7")
ORDER = ("p1", "p2a", "p2b", "p2c", "p3", "p4a", "p4b", "p5", "s5", "p7")          # s5: real next to sim, the v3 clip
SHORT = ("p1", "p2a", "p4a")
NEEDED = ("results/modal/m_m1_dev.json", "results/hf/o_base.json", "results/modal/m_gate_a.json", "results/base_set_a_rescored.json", "results/modal/m_m1b_base_fewshot.json",
          "results/modal/m_m1b_tuned.json", "results/multi_v1b_base_fewshot_scored.json", "results/multi_v1b_tuned_scored.json", "data/heldout_v2_set_a.jsonl")
NEVER = ("test_v0", "fresh_v0", "heldout_v1", "heldout_v2_set_b", "heldout_rare", "rl_pool")

app = modal.App("render-job")
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([]).apt_install("fonts-dejavu-core", "ffmpeg", "libegl1", "libgl1", "libosmesa6", "libglfw3")
         .run_commands("pip install 'mujoco==3.17.0'").env({"PYTHONPATH": "/checkout", "HF_HOME": f"{MOUNT}/hf"}))
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    staged = Path(tempfile.mkdtemp(prefix="render_v4_")) / "scenespec"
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


def _env(gl):
    from scenespec.bootstrap import bootstrap_menagerie      # noqa: PLC0415

    return dict(os.environ, MUJOCO_GL=gl, SCENESPEC_MENAGERIE=str(bootstrap_menagerie(tempfile.mkdtemp(prefix="v4_"))["root"]), VIDEO_LIBRARY="scenespec.video.library_hook:shape")


def _clip(job, gl):
    import subprocess      # noqa: PLC0415
    import time      # noqa: PLC0415

    start = time.time()
    out = Path(OUT) / job["folder"]
    out.mkdir(parents=True, exist_ok=True)
    env = dict(_env(gl), **job.get("env", {}))
    command = ["python", "-m", "scenespec.video.v4", "clip", "--clip", job["clip"], "--out", str(out), "--tiles", f"{OUT}/tiles", "--scale", str(job.get("scale", 1.0))]
    volume.reload()
    done = subprocess.run(command, cwd="/checkout", env=env, capture_output=True, text=True)
    volume.commit()
    return dict(clip=job["clip"], returncode=done.returncode, seconds=round(time.time() - start, 1), log=(done.stdout + done.stderr)[-2500:])


@app.function(image=image, gpu="T4", volumes={MOUNT: volume}, secrets=[secret], timeout=3000, max_containers=10)
def render_gpu(job: dict) -> dict:
    return _clip(job, "egl")


@app.function(image=image, cpu=4, memory=8192, volumes={MOUNT: volume}, secrets=[secret], timeout=3000, max_containers=4)
def render_cpu(job: dict) -> dict:
    return _clip(job, "osmesa")


@app.function(image=image, cpu=2, memory=6144, volumes={MOUNT: volume}, secrets=[secret], timeout=3000, max_containers=30)
def tiles_chunk(args: tuple) -> int:
    import subprocess      # noqa: PLC0415

    k, rows = args
    folder = Path(OUT) / "tiles"
    folder.mkdir(parents=True, exist_ok=True)
    plan = Path(tempfile.mkdtemp()) / "rows.json"
    plan.write_text(json.dumps(rows))
    volume.reload()
    done = subprocess.run(["python", "-m", "scenespec.video.v4", "tiles", "--rows", str(plan), "--out", str(folder / f"chunk_{k:03d}.npz")], cwd="/checkout", env=_env("osmesa"), capture_output=True, text=True)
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
    for wall in tile_rows(json.loads(Path("/checkout/scenespec/video/shots_v4.json").read_text())):
        for r in wall["rows"]:
            for who in ("base", "ours"):
                rows.append(dict(key=f"{wall['name'][:8]}|{r['id']}|{who}", text=r[who], task=r["task"], multi=wall["multi"]))
    return rows


@app.function(image=image, cpu=4, volumes={MOUNT: volume}, secrets=[secret], timeout=3000)
def assemble(name: str, upload: bool) -> dict:
    import subprocess      # noqa: PLC0415

    import numpy as np      # noqa: PLC0415
    from PIL import Image      # noqa: PLC0415

    volume.reload()
    out = Path(OUT) / "full"
    src = {c: (Path(MOUNT) / "video_v0" / "full" if c == "s5" else out) for c in ORDER}
    run = lambda *command: subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *command], check=True, cwd=out)      # noqa: E731
    (out / "list.txt").write_text("".join(f"file '{src[c] / (c + '.mp4')}'\n" for c in ORDER))
    run("-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", f"{name}.mp4")
    (out / "short.txt").write_text("".join(f"file '{out / (c + '.mp4')}'\n" for c in SHORT))
    run("-f", "concat", "-safe", "0", "-i", "short.txt", "-c", "copy", f"{name}_short.mp4")
    infos = {c: json.loads((src[c] / f"{c}.json").read_text()) for c in ORDER}
    stills = np.concatenate([np.load(src[c] / f"{c}.stills.npy") for c in ORDER if len(np.load(src[c] / f"{c}.stills.npy"))])
    cols = 6
    pad = (-len(stills)) % cols
    sheet = np.concatenate([stills, np.zeros((pad, *stills.shape[1:]), np.uint8)]).reshape(-1, cols, *stills.shape[1:])
    Image.fromarray(np.concatenate([np.concatenate(list(row), 1) for row in sheet], 0)).save(out / f"{name}_frames.jpg", quality=88)
    shot_list, t = [], 0.0
    for c in ORDER:
        for row in infos[c]["rows"]:
            shot_list.append(dict(clip=c, start_s=round(t, 2), end_s=round(t + infos[c]["seconds"], 2), **row))
        t += infos[c]["seconds"]
    (out / f"{name}_shot_list.json").write_text(json.dumps(shot_list, indent=1))
    for c in SHORT:
        run("-i", f"{c}.mp4", "-vf", "fps=10,scale=560:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", f"{name}_{c}.gif")
        if (out / f"{name}_{c}.gif").stat().st_size > 5_000_000:
            run("-i", f"{c}.mp4", "-vf", "fps=8,scale=420:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer:bayer_scale=5", f"{name}_{c}.gif")
    files = [f"{name}.mp4", f"{name}_short.mp4", f"{name}_frames.jpg", f"{name}_shot_list.json"] + [f"{name}_{c}.gif" for c in SHORT]
    if upload:
        from huggingface_hub import HfApi      # noqa: PLC0415

        api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
        for f in files:
            api.upload_file(path_or_fileobj=str(out / f), path_in_repo=f"video_v0/{f}", repo_id=DATASET, repo_type="dataset", commit_message="Video v4")
    volume.commit()
    small = {f: (out / f).read_bytes() for f in files if (out / f).stat().st_size < 10_000_000}
    return dict(seconds=round(t, 2), sizes={f: (out / f).stat().st_size for f in files}, files=small, clips={c: infos[c]["seconds"] for c in ORDER})


@app.local_entrypoint()
def main(mode: str = "preview", out: str = "scenespec/media/video_v4", name: str = "entry_video_v4", skip_tiles: bool = False, clips: str = ""):
    import base64      # noqa: PLC0415

    Path(out).mkdir(parents=True, exist_ok=True)
    if not skip_tiles:
        rows = plan_tiles.remote()
        chunks = [(k, rows[i: i + 40]) for k, i in enumerate(range(0, len(rows), 40))]
        print(json.dumps(dict(tile_rows=len(rows), chunks=len(chunks), tiles=sum(tiles_chunk.map(chunks)))))
    if mode == "preview":
        jobs = [dict(clip="p1", folder="preview"), dict(clip="p3", folder="preview", env=dict(V4_REEL_LIMIT="1"))]
        cpu = [dict(clip="p4a", folder="preview", env=dict(V4_STILL="1"))]
    else:
        keep = set(clips.split(",")) if clips else None          # --clips: re-render only these; the others are reused from the folder
        jobs = [dict(clip=c, folder="full") for c in GPU_CLIPS if keep is None or c in keep]
        cpu = [dict(clip=c, folder="full") for c in CPU_CLIPS if keep is None or c in keep]
    results = list(render_gpu.map(jobs)) + list(render_cpu.map(cpu))
    for r in results:
        print(json.dumps({k: (v if k != "log" or r["returncode"] else "") for k, v in r.items()}))
    assert all(r["returncode"] == 0 for r in results), "a clip failed"
    if mode == "preview":
        print(json.dumps(dict(preview="stills are in the volume folder video_v4/preview")))
        return
    done = assemble.remote(name, True)
    for f, data in done["files"].items():
        (Path(out) / f).write_bytes(data)
    print(json.dumps(dict(name=name, seconds=done["seconds"], sizes=done["sizes"], clips=done["clips"], written=sorted(done["files"]))))
