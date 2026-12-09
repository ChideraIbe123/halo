"""Modal jobs for the shape library (pictures only). Everything from the source set stays on Modal: the volume
`halo-runs` (folder library/) and a private Hugging Face dataset repo. Costs money: estimate first.

    modal run scenespec/cloud/library_job.py --mode scan                 # read the card, the manifest and a few objects
    modal run scenespec/cloud/library_job.py --mode convert --step 250 --out <sheet.jpg>     # a pilot: every 250th object, and a sheet of the shapes
    modal run scenespec/cloud/library_job.py --mode convert --step 1     # every object
"""
import json
import os
import subprocess
from pathlib import Path

import modal

MOUNT = "/mnt/halo"
SOURCE = "nvidia/USDCraft-10K"
LIB = f"{MOUNT}/library"
REPO = "Chidera123/shapes-private"
KEEP = ("handheld", "tabletop")

app = modal.App("cpu-job")
image = (modal.Image.debian_slim(python_version="3.11").apt_install("libgl1", "libglib2.0-0", "libegl1", "libosmesa6", "fonts-dejavu-core", "ffmpeg")
         .pip_install("huggingface_hub==1.8.0", "usd-core", "trimesh", "numpy", "pillow", "fast-simplification", "mujoco==3.17.0", "scipy").env({"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", "PYTHONPATH": "/checkout"}))
if modal.is_local():
    import shutil
    import tempfile

    staged = Path(tempfile.mkdtemp(prefix="lib_job_")) / "scenespec"
    shutil.copytree(Path(__file__).resolve().parents[1], staged, ignore=shutil.ignore_patterns("results", "__pycache__", "*.pyc", "sft_*", "*.jsonl", "media", "trial", "space", "meshes_v0", "*.csv", "*evidence*", "*estimates*", "name_pool*", "broad_v10*"))
    image = image.add_local_dir(staged, "/checkout/scenespec").add_local_dir(Path(__file__).resolve().parents[1] / "media" / "meshes_v1", "/checkout/scenespec/media/meshes_v1")
volume = modal.Volume.from_name("halo-runs", version=2)
secret = modal.Secret.from_name("huggingface-secret")


@app.function(image=image, volumes={MOUNT: volume}, secrets=[secret], timeout=1800, cpu=2)
def scan(show: int = 3) -> dict:
    import csv

    from huggingface_hub import HfApi, hf_hub_download

    src = Path(LIB) / "src"
    src.mkdir(parents=True, exist_ok=True)
    readme = Path(hf_hub_download(SOURCE, "README.md", repo_type="dataset", local_dir=src)).read_text()
    rows = list(csv.DictReader(open(hf_hub_download(SOURCE, "manifest.csv", repo_type="dataset", local_dir=src))))
    out = dict(readme_chars=len(readme), readme_head=readme[:6000], manifest_rows=len(rows), manifest_columns=list(rows[0].keys()), manifest_first=rows[:2])
    for column in rows[0]:
        values = {r[column] for r in rows}
        if len(values) <= 40:
            out.setdefault("small_columns", {})[column] = {v: sum(r[column] == v for r in rows) for v in sorted(values)}
    api = HfApi()
    first = rows[0]
    guess = next((v for v in first.values() if "/" in str(v)), None)
    out["path_like_value"] = guess
    if guess:
        folder = str(guess).rsplit("/", 1)[0] if "." in str(guess).rsplit("/", 1)[-1] else str(guess)
        files = [dict(path=f.path, size=getattr(f, "size", None)) for f in api.list_repo_tree(SOURCE, path_in_repo=folder, repo_type="dataset", recursive=True)]
        out["first_object_files"] = files[:40]
        for f in files:
            if f["path"].endswith((".json", ".yaml", ".yml", ".txt")) and (f["size"] or 0) < 20000:
                out.setdefault("first_object_texts", {})[f["path"]] = Path(hf_hub_download(SOURCE, f["path"], repo_type="dataset", local_dir=src)).read_text()[:3000]
    volume.commit()
    return out


def get(url, token, tries=8):
    """One GET of a file of the source set, waiting out the Hub's request limit."""
    import time
    import urllib.error
    import urllib.request

    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": f"Bearer {token}", "User-Agent": "python-client"}), timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            wait = error.headers.get("Retry-After") or (error.headers.get("RateLimit") or "").partition("t=")[2].split(";")[0]
            time.sleep(min(300.0, float(wait) + 1.0) if str(wait).replace(".", "").isdigit() else 20.0 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
            time.sleep(10.0)


@app.function(image=image, volumes={MOUNT: volume}, secrets=[secret], timeout=7000, cpu=1, memory=3072, max_containers=12)
def convert_chunk(rows: list) -> list:
    """Read each object's meta file; for the handheld and tabletop ones fetch the sidecar and the stage, convert, save on the
    volume. One request per file; an object already done on the volume is not fetched again."""
    import sys
    import tempfile
    import urllib.parse

    sys.path.insert(0, "/checkout")
    from scenespec.library.convert import convert

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    url = lambda path: f"https://huggingface.co/datasets/{SOURCE}/resolve/main/" + urllib.parse.quote(path)      # noqa: E731
    (Path(LIB) / "records").mkdir(parents=True, exist_ok=True)
    out = []
    for row in rows:
        saved = Path(LIB) / "records" / f'{row["object_id"]}.json'
        if saved.exists():
            record = json.loads(saved.read_text())
            if record["status"] != "failed" and (record["status"] != "converted" or (Path(LIB) / record["mesh"]).exists()):
                out.append(record)
                continue
        record = dict(object_id=row["object_id"], path=row["path"], group=row["group"], category_id=row["category_id"], category=row["category"], title=row["title"], prompt=row["prompt"],
                      physics_type=row["physics_type"], part_count=int(row["part_count"]), has_textures=row["has_textures"] == "true")
        try:
            meta = json.loads(get(url(f'{row["path"]}/meta.json'), token))
            record.update(size_class=meta.get("size_class"), scene=meta.get("scene"), domain=meta.get("domain"), material=meta.get("material"))
            if meta.get("size_class") in KEEP:
                entry = meta["assets"]["physx"]["entry"]
                side = json.loads(get(url(f'{row["path"]}/{entry.rsplit(".", 1)[0]}.json'), token))
                record.update(mass_kg=side.get("mass"), size_m=side.get("asset_extents"))
                with tempfile.NamedTemporaryFile(suffix=".usdc") as file:
                    file.write(get(url(f'{row["path"]}/{entry}'), token))
                    file.flush()
                    mesh = f'meshes/{row["category_id"]}/{row["object_id"]}.npz'
                    target = Path(LIB) / mesh
                    target.parent.mkdir(parents=True, exist_ok=True)
                    record.update(mesh=mesh, **convert(file.name, target), status="converted")
                record["bytes"] = target.stat().st_size
            else:
                record["status"] = "not kept: size class"
        except Exception as error:      # noqa: BLE001 - one bad object must not stop the chunk
            record.update(status="failed", error=f"{type(error).__name__}: {str(error)[:160]}")
        saved.write_text(json.dumps(record))
        out.append(record)
    volume.commit()
    return out


@app.function(image=image, volumes={MOUNT: volume}, timeout=1200, cpu=4, memory=8192, retries=0)
def thumbs(meshes: list, tile: int = 220, cols: int = 8) -> bytes:
    """A grid of the converted shapes as a JPEG, drawn with MuJoCo on CPU, to check the conversion by eye."""
    import io

    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw

    tiles = []
    for name, label in meshes:
        d = np.load(Path(LIB) / name)
        v, f, g, rgb = d["v"].astype(float), d["f"], d["g"], d["rgb"]
        v = (v - (v.min(0) + v.max(0)) / 2) / max((v.max(0) - v.min(0)).max(), 1e-6) * 0.3
        spec = mujoco.MjSpec()
        spec.worldbody.add_light(pos=[0.4, -0.4, 1.0], dir=[-0.3, 0.3, -1])
        try:
            for k in range(len(rgb)):
                faces = f[g == k]
                if len(faces) < 4:
                    continue
                used, local = np.unique(faces, return_inverse=True)
                mesh = spec.add_mesh(name=f"m{k}")
                mesh.uservert, mesh.userface = v[used].astype(np.float32).ravel().tolist(), local.reshape(-1, 3).astype(np.int32).ravel().tolist()
                mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", rgba=[*rgb[k], 1], contype=0, conaffinity=0)
            model = spec.compile()
            model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.5, 0.6
            renderer = mujoco.Renderer(model, tile, tile)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (0, 0, 0), 0.62, 140, -25
            renderer.update_scene(data, cam)
            frame = renderer.render().copy()
            frame[frame.sum(2) == 0] = (236, 240, 245)
            picture = Image.fromarray(frame)
            renderer.close()
        except Exception as error:      # noqa: BLE001
            picture = Image.new("RGB", (tile, tile), (250, 220, 220))
            ImageDraw.Draw(picture).text((6, 100), str(error)[:60], fill=(120, 0, 0))
        ImageDraw.Draw(picture).text((5, 4), label[:34], fill=(20, 20, 20))
        tiles.append(picture)
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * tile, (i // cols) * tile))
    buffer = io.BytesIO()
    sheet.save(buffer, "JPEG", quality=85)
    return buffer.getvalue()


def manifest_rows():
    import csv

    from huggingface_hub import hf_hub_download

    return list(csv.DictReader(open(hf_hub_download(SOURCE, "manifest.csv", repo_type="dataset", local_dir=f"{LIB}/src"))))


@app.function(image=image, volumes={MOUNT: volume}, secrets=[secret], timeout=7200, cpu=1)
def run(step: int = 250, chunk: int = 25) -> dict:
    """Convert every `step`-th object of the manifest (step 1: all) over many containers; write the records on the volume."""
    rows = manifest_rows()[::step]
    chunks = [rows[i: i + chunk] for i in range(0, len(rows), chunk)]
    records = [r for part in convert_chunk.map(chunks, order_outputs=False) for r in part]
    name = "records_all.json" if step == 1 else f"records_step{step}.json"
    (Path(LIB) / name).write_text(json.dumps(records))
    volume.commit()
    by = lambda key: {v: sum(r.get(key) == v for r in records) for v in sorted({str(r.get(key)) for r in records})}      # noqa: E731
    done = [r for r in records if r["status"] == "converted"]
    return dict(objects=len(records), status=by("status"), size_class=by("size_class"), converted=len(done), bytes=sum(r["bytes"] for r in done), faces_median=sorted(r["faces"] for r in done)[len(done) // 2] if done else None,
                groups={k: sum(r["groups"] == k for r in done) for k in range(1, 7)}, no_colour_faces=sum(r["no_colour"] for r in done), skipped_collision=sum(r["skipped_collision"] for r in done),
                failed=[(r["object_id"], r["error"]) for r in records if r["status"] == "failed"][:12],
                sample=[(r["mesh"], f'{r["category"]}: {r["title"]}') for r in done][:48], size_check=[(r["object_id"], r["size_m"], r["extents_m"]) for r in done[:6]])


NOTICE = """Shapes for pictures, converted from NVIDIA USDCraft-10K.

Source: the Hugging Face dataset nvidia/USDCraft-10K (https://huggingface.co/datasets/nvidia/USDCraft-10K), licensed
under the Apache License, Version 2.0. Paper: "USDCraft: Geometrically Grounded Programmatic Modeling of Articulated
3D Assets for Simulation", arXiv:2610.11322. Author of the assets: NVIDIA.

Changes made to the source files: of the 10,000 objects only those whose size class is handheld or tabletop are
kept; each object's flattened USD stage was converted to one triangle mesh in its rest pose (a jointed object is one
fixed shape; joints, collision shapes, masses and physics materials are left out); each triangle carries the constant
colour of its material (textures are not included); colours are merged to at most 6 groups; meshes over 30,000
triangles were reduced. The index holds each object's id, category, title, prompt text, size and mass as the source
states them. These files are for drawing pictures only.
"""
CARD = """---
license: apache-2.0
---
Private working copy. Shapes converted from nvidia/USDCraft-10K (Apache 2.0, arXiv:2610.11322). See NOTICE and LICENSE.

- `index.json`: one row per object: id, category, title, prompt text, size and mass from its sidecar file, mesh path.
- `meshes/<category id>/<object id>.npz`: `v` vertices in metres (Z up, rest pose), `f` triangles, `g` colour group per triangle, `rgb` group colours.
"""


@app.function(image=image, volumes={MOUNT: volume}, secrets=[secret], timeout=3600, cpu=2, memory=4096)
def publish(records_name: str = "records_all.json", upload: bool = True) -> dict:
    """Build the index from the conversion records and put the shapes, the index, the licence and the notice in the private repo."""
    import urllib.request

    from huggingface_hub import HfApi

    volume.reload()
    records = json.loads((Path(LIB) / records_name).read_text())
    done = [r for r in records if r["status"] == "converted" and (Path(LIB) / r["mesh"]).exists()]
    keys = ("object_id", "category_id", "category", "title", "prompt", "group", "size_class", "physics_type", "material", "size_m", "mass_kg", "mesh", "faces", "groups", "colours")
    index = dict(note="Shapes converted from nvidia/USDCraft-10K (Apache 2.0, arXiv:2610.11322); pictures only. size_m and mass_kg are from each object's sidecar file.", source="nvidia/USDCraft-10K",
                 objects=[{k: r.get(k) for k in keys} for r in done])
    (Path(LIB) / "index.json").write_text(json.dumps(index))
    (Path(LIB) / "NOTICE").write_text(NOTICE)
    (Path(LIB) / "README.md").write_text(CARD)
    (Path(LIB) / "LICENSE").write_bytes(urllib.request.urlopen("https://www.apache.org/licenses/LICENSE-2.0.txt", timeout=60).read())
    volume.commit()
    by = lambda key, rows: {v: sum(str(r.get(key)) == v for r in rows) for v in sorted({str(r.get(key)) for r in rows})}      # noqa: E731
    out = dict(manifest_objects=len(records), status=by("status", records), size_class=by("size_class", records), converted=len(done), failed=[(r["object_id"], r.get("error")) for r in records if r["status"] == "failed"][:20],
               failed_count=sum(r["status"] == "failed" for r in records), mesh_bytes=sum(r["bytes"] for r in done), faces_median=sorted(r["faces"] for r in done)[len(done) // 2] if done else None,
               reduced=sum(r["faces"] < r["faces_before"] for r in done), categories=len({r["category_id"] for r in done}), with_textures_in_source=sum(bool(r.get("has_textures")) for r in done))
    if upload:
        api = HfApi()
        api.create_repo(REPO, repo_type="dataset", private=True, exist_ok=True)
        api.upload_large_folder(repo_id=REPO, repo_type="dataset", folder_path=LIB, allow_patterns=["meshes/**", "index.json", "NOTICE", "README.md", "LICENSE"])
        info = api.dataset_info(REPO, files_metadata=True)
        out.update(repo=REPO, private=info.private, repo_files=len(info.siblings), repo_bytes=sum(s.size or 0 for s in info.siblings))
    small = dict(index, objects=[dict(o, prompt=o["prompt"][:240]) for o in index["objects"]])
    out["index_small"] = small
    return out


@app.function(image=image, volumes={MOUNT: volume}, secrets=[secret], timeout=3000, cpu=4, memory=8192, retries=0)
def sheet(rows: list, cols: int = 3) -> dict:
    """A contact sheet: each scene with the old look (mesh table or box) beside the new look (library shape first)."""
    import io
    import sys
    import tempfile

    sys.path.insert(0, "/checkout")
    from PIL import Image, ImageDraw, ImageFont

    from scenespec.analysis import look
    from scenespec.bootstrap import bootstrap_menagerie
    from scenespec.demo.pipeline import find_font
    from scenespec.spec import parse_spec

    volume.reload()
    look.FONT = find_font()
    menagerie = Path(bootstrap_menagerie(tempfile.mkdtemp(prefix="lib_"))["root"])
    font, tiles, report = ImageFont.truetype(look.FONT, 15), [], []
    for r in rows:
        task = dict(text=r["task"], contract=dict(object=r["object"], target=r["target"], relation=r["relation"]), object_name=r["object_name"])
        pair, sources = [], []
        for mode in ("looks", "library"):
            scene = look.Scene(parse_spec(r["spec"]), task, menagerie, mesh=mode)
            pair.append(Image.fromarray(scene.still()).resize((480, 360)))
            sources.append(scene.shape_source)
            row = getattr(scene, "library_row", None)
            scene.close()
        tile = Image.new("RGB", (960, 384), (255, 255, 255))
        tile.paste(pair[0], (0, 24))
        tile.paste(pair[1], (480, 24))
        label = f'{r["id"]}  old: {sources[0]}   new: {sources[1]}' + (f' = {row["category"]}: {row["title"]} (level {row["match_level"]})' if row else "")
        ImageDraw.Draw(tile).text((6, 4), label[:150], font=font, fill=(20, 20, 20))
        tiles.append(tile)
        report.append(dict(id=r["id"], task=r["task"], object_name=r["object_name"], old=sources[0], new=sources[1], library_object=row["object_id"] if row else None,
                           library_title=f'{row["category"]}: {row["title"]}' if row else None, match_level=row["match_level"] if row else None))
    lines = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * 960, lines * 384), (255, 255, 255))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * 960, (i // cols) * 384))
    buffer = io.BytesIO()
    out.save(buffer, "JPEG", quality=84)
    return dict(jpeg=buffer.getvalue(), report=report)


@app.function(image=image, volumes={MOUNT: volume}, secrets=[secret], timeout=3000, cpu=2, memory=6144, retries=0, max_containers=24)
def render_row(row: dict) -> dict:
    """The demo's own picture (and clip, when asked) of one saved scene, drawn on CPU with the library look."""
    import sys
    import tempfile

    sys.path.insert(0, "/checkout")
    from scenespec.bootstrap import bootstrap_menagerie
    from scenespec.demo.pipeline import render

    volume.reload()
    task = dict(text=row["task"], contract=dict(object=row["object"], target=row["target"], relation=row["relation"]), object_name=row["object_name"])
    out = render(row["spec"], task, bootstrap_menagerie(tempfile.mkdtemp(prefix="lib_"))["root"], clip=bool(row.get("clip")))
    return dict(id=row["id"], **out)


@app.function(image=image, volumes={MOUNT: volume}, secrets=[secret], timeout=1800, cpu=2, memory=6144, retries=0, max_containers=24)
def render_story(row: dict) -> dict:
    """Demo v2 (scenespec/demo/stored_v2.py): an example's two sides (base Gemma and the entry, judged and drawn with one
    variant), or one gallery or pair scene, under the video v11 rules."""
    import sys
    import tempfile

    sys.path.insert(0, "/checkout")
    from scenespec.bootstrap import bootstrap_menagerie
    from scenespec.demo.pipeline import both_sides, object_box, render
    from scenespec.library import shapes

    volume.reload()
    men = bootstrap_menagerie(tempfile.mkdtemp(prefix="lib_"))["root"]
    if row["kind"] == "example":
        return dict(id=row["id"], **both_sides(row["task"], row["base"], row["entry"], {}, men, verdicts=(row["base_verdict"], row["entry_verdict"])))
    picked = shapes.resting_row(row["task"]["contract"]["object"], object_box(row["entry"]))
    return dict(id=row["id"], after=render(row["entry"], row["task"], men, clip=False, pinned=True, row=picked))


@app.local_entrypoint()
def main(mode: str = "scan", step: int = 250, out: str = ""):
    if mode == "scan":
        result = scan.remote()
        print(json.dumps({k: result[k] for k in ("manifest_rows", "manifest_columns")}, indent=1))
    elif mode == "render":          # `out`: a JSON file with scene rows; writes <id>.jpg (and <id>.mp4) and render.json beside it
        import base64

        rows, folder, report = json.loads(Path(out).read_text()), Path(out).parent, []
        for result in render_row.map(rows, order_outputs=False):
            (folder / f'{result["id"]}.jpg').write_bytes(base64.b64decode(result["picture"]))
            if result.get("clip"):
                (folder / f'{result["id"]}.mp4').write_bytes(base64.b64decode(result["clip"]))
            report.append(dict(id=result["id"], mesh=result["mesh"], shape_source=result["shape_source"], shape=result["shape"], clip=bool(result.get("clip"))))
        (folder / "render.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(dict(rendered=len(report), by_source={k: sum(r["shape_source"] == k for r in report) for k in ("library", "mesh table", "box")})))
    elif mode == "story":          # `out`: rows.json of scenespec/demo/stored_v2.py; writes <id>_<side>.jpg / .mp4 and story.json beside it
        import base64

        rows, folder, report = json.loads(Path(out).read_text()), Path(out).parent, {}
        for result in render_story.map(rows, order_outputs=False):
            entry = {}
            for name in ("before", "after"):
                got = result.get(name)
                if got is None:
                    continue
                for field, ext in (("picture", "jpg"), ("clip", "mp4")):
                    if got.get(field):
                        (folder / f'{result["id"]}_{name}.{ext}').write_bytes(base64.b64decode(got.pop(field)))
                        got[field] = f'{result["id"]}_{name}.{ext}'
                entry[name] = got
            report[result["id"]] = entry
        (folder / "story.json").write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({k: {n: dict(badges=v.get("badges"), failed=v.get("failed"), passes=v.get("passes"), shape=v.get("shape_source")) for n, v in e.items()} for k, e in report.items() if k.startswith("ex")}))
    elif mode == "sheet":
        rows = json.loads(Path(out).read_text())          # `out`: a JSON file with the scene rows; the sheet is written beside it
        result = sheet.remote(rows)
        Path(out).with_suffix(".jpg").write_bytes(result["jpeg"])
        Path(out).with_suffix(".report.json").write_text(json.dumps(result["report"], indent=1) + "\n")
        print(json.dumps(result["report"]))
    elif mode == "publish":
        result = publish.remote(records_name="records_all.json" if step == 1 else f"records_step{step}.json", upload=step == 1)
        index = result.pop("index_small")
        Path(out or "scenespec/library/index_v0.json").write_text(json.dumps(index) + "\n")
        print(json.dumps(result, indent=1))
    elif mode == "convert":
        result = run.remote(step=step)
        sample = result.pop("sample")
        print(json.dumps(result, indent=1))
        if out:
            Path(out).write_bytes(thumbs.remote(sample))
            print("thumbs:", out)
