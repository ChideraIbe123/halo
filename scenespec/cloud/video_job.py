"""Render the entry video on Modal: one container per clip, then one that joins them. Looks only; costs money.

    modal run scenespec/cloud/video_job.py --mode test                      # 15 seconds of shot 1 and a sheet of stills
    modal run scenespec/cloud/video_job.py --mode full [--library module:function]
Outputs land on the volume under video_v0/ and, for the finished videos, in the private dataset repo under video_v0/.
The local entrypoint writes the small files (stills, GIFs, the short cut, the shot list) to --out.
"""
import os
import shutil
import tempfile
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT, OUT = "/mnt/halo", "/mnt/halo/video_v0"
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/checkout")
DATASET = "Chidera123/gemma4-lora-main-files"
ORDER = ("s1a", "s1b", "s1c", "s2a", "s2b", "s3", "s4", "s5", "s6")
KEEP_MEDIA = ("meshes_v1", "scenes_v0_montage.jpg")

app = modal.App("render-job")
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([]).apt_install("fonts-dejavu-core", "ffmpeg", "libegl1", "libgl1", "libosmesa6", "libglfw3")
         .run_commands("pip install 'mujoco==3.17.0'").env({"PYTHONPATH": "/checkout", "HF_HOME": f"{MOUNT}/hf"}))
if modal.is_local():
    staged = Path(tempfile.mkdtemp(prefix="render_job_")) / "scenespec"
    shutil.copytree(REPO / "scenespec", staged, ignore=lambda folder, names: [n for n in names if n in ("results", "__pycache__", "trial", "space") or n.endswith(".pyc") or n.startswith(("sft_", "train_v"))
                                                                                or any(k in n for k in ("test_v0", "fresh_v0", "heldout_v1", "heldout_v2", "heldout_rare", "rl_pool", "broad_v10", "name_pool"))
                                                                                or (Path(folder).name == "media" and n not in KEEP_MEDIA)])
    pairs = Path(os.environ["VIDEO_PAIRS"]) if os.environ.get("VIDEO_PAIRS") else None
    if pairs is not None and (pairs / "pairs").is_dir():
        shutil.copytree(pairs / "pairs", staged / "video" / "pairs" / "pairs")
        shutil.copy(pairs / "pairs.json", staged / "video" / "pairs" / "pairs.json")
    image = image.add_local_dir(staged, "/checkout/scenespec")
volume = modal.Volume.from_name("halo-runs", version=2)
secret = modal.Secret.from_name("huggingface-secret")


@app.function(image=image, gpu=os.environ.get("VIDEO_GPU", "T4"), volumes={MOUNT: volume}, secrets=[secret], timeout=3000, max_containers=10)
def render(job: dict) -> dict:
    import json      # noqa: PLC0415
    import subprocess      # noqa: PLC0415
    import time      # noqa: PLC0415

    from scenespec.bootstrap import bootstrap_menagerie      # noqa: PLC0415

    start = time.time()
    env = dict(os.environ, MUJOCO_GL="egl", SCENESPEC_MENAGERIE=str(bootstrap_menagerie(tempfile.mkdtemp(prefix="v_"))["root"]), VIDEO_LIBRARY=job.get("library", ""))
    out = Path(OUT) / job["folder"]
    out.mkdir(parents=True, exist_ok=True)
    command = ["python", "-m", "scenespec.video.make", "clip", "--shots", "scenespec/video/shots_v0.json", "--clip", job["clip"], "--out", str(out), "--scale", str(job.get("scale", 1.0)),
               "--pairs", "scenespec/video/pairs", "--montage", "scenespec/media/scenes_v0_montage.jpg"] + (["--seconds", str(job["seconds"])] if job.get("seconds") else [])
    done = subprocess.run(command, cwd="/checkout", env=env, capture_output=True, text=True)
    volume.commit()
    info = json.loads((out / f"{job['clip']}.json").read_text()) if done.returncode == 0 else {}
    return dict(clip=job["clip"], returncode=done.returncode, seconds=round(time.time() - start, 1), log=(done.stdout + done.stderr)[-1500:], info=info)


@app.function(image=image, volumes={MOUNT: volume}, secrets=[secret], timeout=3000, cpu=4)
def assemble(folder: str, clips: list, name: str, extras: bool, upload: bool) -> dict:
    """Join the clips of `folder` into <name>.mp4; with `extras` also the short cut, three GIFs and the frame sheet."""
    import json      # noqa: PLC0415
    import subprocess      # noqa: PLC0415

    import numpy as np      # noqa: PLC0415
    from PIL import Image      # noqa: PLC0415

    volume.reload()
    out = Path(OUT) / folder
    run = lambda *command: subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *command], check=True, cwd=out)      # noqa: E731
    (out / "list.txt").write_text("".join(f"file '{c}.mp4'\n" for c in clips))
    run("-f", "concat", "-safe", "0", "-i", "list.txt", "-c", "copy", f"{name}.mp4")
    infos = [json.loads((out / f"{c}.json").read_text()) for c in clips]
    stills = np.concatenate([np.load(out / f"{c}.stills.npy") for c in clips if len(np.load(out / f"{c}.stills.npy"))])
    cols = 6
    pad = (-len(stills)) % cols
    sheet = np.concatenate([stills, np.zeros((pad, *stills.shape[1:]), np.uint8)]).reshape(-1, cols, *stills.shape[1:])
    Image.fromarray(np.concatenate([np.concatenate(list(row), 1) for row in sheet], 0)).save(out / f"{name}_frames.jpg", quality=88)
    files = {f"{name}_frames.jpg": (out / f"{name}_frames.jpg").read_bytes()}
    shot_list, t = [], 0.0
    for c, info in zip(clips, infos):
        for row in info["rows"]:
            shot_list.append(dict(clip=c, start_s=round(t, 2), end_s=round(t + info["seconds"], 2), **row))
        t += info["seconds"]
    files[f"{name}_shot_list.json"] = json.dumps(shot_list, indent=1).encode()
    sizes = {f"{name}.mp4": (out / f"{name}.mp4").stat().st_size}
    if extras:
        cut = [c for c in ("s1a", "s2a", "s6") if c in clips]          # the short cut: one task, one comparison, the end card
        (out / "short.txt").write_text("".join(f"file '{c}.mp4'\n" for c in cut))
        run("-f", "concat", "-safe", "0", "-i", "short.txt", "-c", "copy", f"{name}_short.mp4")
        sizes[f"{name}_short.mp4"] = (out / f"{name}_short.mp4").stat().st_size
        for c in ("s1a", "s2a", "s3"):
            if c in clips:
                run("-i", f"{c}.mp4", "-vf", "fps=10,scale=560:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4", f"{name}_{c}.gif")
                if (out / f"{name}_{c}.gif").stat().st_size > 5_000_000:
                    run("-i", f"{c}.mp4", "-vf", "fps=8,scale=420:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer:bayer_scale=5", f"{name}_{c}.gif")
                files[f"{name}_{c}.gif"] = (out / f"{name}_{c}.gif").read_bytes()
                sizes[f"{name}_{c}.gif"] = len(files[f"{name}_{c}.gif"])
    for f in (f"{name}.mp4", f"{name}_short.mp4"):
        if (out / f).exists() and (out / f).stat().st_size < 10_000_000:
            files[f] = (out / f).read_bytes()
    if upload:
        from huggingface_hub import HfApi      # noqa: PLC0415

        api = HfApi(token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
        for f in [f"{name}.mp4", f"{name}_short.mp4", f"{name}_frames.jpg", f"{name}_shot_list.json"] + [k for k in files if k.endswith(".gif")]:
            if (out / f).exists():
                api.upload_file(path_or_fileobj=str(out / f), path_in_repo=f"video_v0/{f}", repo_id=DATASET, repo_type="dataset", commit_message="Video files")
            elif f in files:
                api.upload_file(path_or_fileobj=files[f], path_in_repo=f"video_v0/{f}", repo_id=DATASET, repo_type="dataset", commit_message="Video files")
    volume.commit()
    return dict(seconds=round(t, 2), sizes=sizes, files=files, clips={c: i["seconds"] for c, i in zip(clips, infos)})


@app.local_entrypoint()
def main(mode: str = "test", out: str = "scenespec/media/video_v0", library: str = "", scale: float = 1.0, name: str = "", clips: str = ""):
    import json      # noqa: PLC0415

    if mode == "test":
        folder, name = "test" + ("_lib" if library else ""), name or ("test_15s" + ("" if library else "_current_meshes"))
        jobs = [dict(clip="s1a", folder=folder, library=library, scale=scale), dict(clip="s1b", folder=folder, library=library, scale=scale, seconds=6.5)]
    else:
        folder, name = "full", name or "entry_video_v0"
        jobs = [dict(clip=c, folder=folder, library=library, scale=scale) for c in ORDER if not clips or c in clips.split(",")]          # --clips: re-render only these; the others are reused from the folder
    results = list(render.map(jobs))
    for r in results:
        print(json.dumps({k: (v if k != "log" or r["returncode"] else "") for k, v in r.items() if k != "info"}))
    assert all(r["returncode"] == 0 for r in results), "a clip failed"
    done = assemble.remote(folder, list(ORDER) if mode == "full" else [j["clip"] for j in jobs], name, mode == "full", mode == "full")
    Path(out).mkdir(parents=True, exist_ok=True)
    for f, data in done["files"].items():
        (Path(out) / f).write_bytes(data)
    print(json.dumps(dict(name=name, seconds=done["seconds"], sizes=done["sizes"], clips=done["clips"], render_seconds={r["clip"]: r["seconds"] for r in results}, written=sorted(done["files"]))))
