"""Pictures and clips of v1 scenes. Cosmetic: a real shape is drawn where the mesh table has one (the box stays the
collision shape), each object gets its own colour, and the caption is the task sentence. Needs mujoco and a GL backend.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.multi.look --items <items.jsonl> --scored <results.json> --answers <outputs.json> --out <folder> [--count 6]
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from scenespec.analysis import look, meshes
from scenespec.compile import TABLE_GEOM, TARGET_BODY
from scenespec.multi import sim
from scenespec.multi.spec import parse_spec

TASK_COLOURS = ((0.16, 0.40, 0.88), (0.85, 0.16, 0.14))
CLUTTER_COLOURS = ((0.55, 0.57, 0.60), (0.70, 0.66, 0.56), (0.45, 0.52, 0.50))
TARGET_COLOUR = (0.93, 0.76, 0.30)
CLIP_FPS = 15


class Scene:
    def __init__(self, spec, item, menagerie):
        self.spec, self.item = spec, item
        bodies, scene = sim.body_names(spec), sim.build_scene_spec(spec, menagerie)
        colours, legend, self.meshes = {}, [], []
        clutter = iter(CLUTTER_COLOURS)
        for o in spec.objects:
            colours[o.name] = TASK_COLOURS[spec.task_objects.index(o.name)] if o.name in spec.task_objects else next(clutter)
            body = bodies[o.name]
            box = next(g for g in scene.body(body).geoms if g.name == f"{body}_geom")
            mesh = meshes.fitted(o.name, 2 * np.asarray(box.size, float))
            if mesh is not None:
                vertices, faces, uv, image = mesh
                asset = scene.add_mesh(name=f"{body}_look")
                asset.uservert, asset.userface = vertices.astype(np.float32).ravel().tolist(), faces.astype(np.int32).ravel().tolist()
                asset.usertexcoord = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]).astype(np.float32).ravel().tolist()
                scene.add_texture(name=f"{body}_look_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(image))
                material = scene.add_material(name=f"{body}_look_mat")
                textures = list(material.textures)
                textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{body}_look_tex"
                material.textures = textures
                asset.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                geom = scene.body(body).add_geom(name=f"{body}_look_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{body}_look", pos=list(box.pos), quat=list(box.quat), rgba=[1, 1, 1, 1], material=f"{body}_look_mat")
                geom.mass, geom.contype, geom.conaffinity = 0.0, 0, 0
                box.rgba = [*list(box.rgba)[:3], 0.0]
                self.meshes.append(o.name)
                colours[o.name] = tuple(meshes.mesh_colour(o.name))
            legend.append((colours[o.name], o.name + (" (to move)" if o.name in spec.task_objects else "")))
        self.model = scene.compile()
        for o in spec.objects:
            if o.name not in self.meshes:
                self.model.geom_rgba[self.model.geom(f"{bodies[o.name]}_geom").id, :3] = colours[o.name]
        for g in range(self.model.ngeom):
            if self.model.geom_bodyid[g] == self.model.body(TARGET_BODY).id:
                self.model.geom_rgba[g, :3] = TARGET_COLOUR
        self.model.geom_rgba[self.model.geom(TABLE_GEOM).id, :3] = look.TABLE
        self.model.vis.headlight.ambient[:], self.model.vis.headlight.diffuse[:], self.model.vis.headlight.specular[:] = 0.52, 0.62, 0.18
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = max(look.WIDTH, self.model.vis.global_.offwidth), max(look.HEIGHT, self.model.vis.global_.offheight)
        points = np.array([o.xy_m for o in spec.objects] + [spec.target.xy_m])
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = (0.25 * 0.2 + 0.75 * points[:, 0].mean(), 0.75 * points[:, 1].mean(), 0.14)
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.0, 148.0, -34.0
        self.renderer = mujoco.Renderer(self.model, look.HEIGHT, look.WIDTH)
        self.overlay = look.caption(item["text"], legend=legend + [(TARGET_COLOUR, item["contract"]["target"])])

    def shot(self, data):
        self.renderer.update_scene(data, self.cam)
        return look.finish(self.renderer.render(), self.overlay)

    def still(self):
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        return self.shot(data)

    def attempt(self):
        frames = []
        checks, _ = sim.run_controller(self.model, self.spec, self.item["contract"]["relation"], on_frame=lambda m, d: frames.append(self.shot(d)))
        return checks, frames


def write_clip(frames, file):
    encoder = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{look.WIDTH}x{look.HEIGHT}", "-r", str(CLIP_FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                "-preset", "veryfast", "-crf", "28", "-movflags", "+faststart", str(file)], stdin=subprocess.PIPE)
    for frame in frames:
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    return encoder.wait() == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("items", "scored", "answers", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    items = [json.loads(line) for line in Path(args.items).read_text().splitlines() if line.strip()]
    results, answers = json.loads(Path(args.scored).read_text())["results"], json.loads(Path(args.answers).read_text())["outputs"]
    text = lambda a: a if isinstance(a, str) else a["greedy"]      # noqa: E731
    with_mesh = set(meshes.table()["names"])
    passed = [t for t in items if results[t["id"]]["passed"]]
    passed.sort(key=lambda t: (-sum(n in with_mesh for n in t["contract"]["objects"]), results[t["id"]]["stage4"] is not True, t["id"]))
    chosen, cells = [], {}
    for t in passed:          # spread over the kinds and name buckets, scenes with a real shape first
        cell = (t["kind"], t["bucket"])
        if cells.get(cell, 0) < max(1, args.count // 4) + (1 if len(chosen) >= 4 else 0) and len(chosen) < args.count:
            cells[cell] = cells.get(cell, 0) + 1
            chosen.append(t)
    out, report, clip = Path(args.out), [], None
    out.mkdir(parents=True, exist_ok=True)
    for k, t in enumerate(chosen):
        scene = Scene(parse_spec(text(answers[t["id"]])), t, Path(args.menagerie))
        Image.fromarray(scene.still()).save(out / f"scene_{k + 1}.jpg", "JPEG", quality=88)
        row = dict(picture=f"scene_{k + 1}.jpg", id=t["id"], kind=t["kind"], bucket=t["bucket"], task=t["text"], real_shapes=scene.meshes, stage4=results[t["id"]]["stage4"])
        if clip is None and results[t["id"]]["stage4"] is True and t["kind"] == "two":
            checks, frames = scene.attempt()
            if all(checks.values()) and write_clip(frames[::2], out / "clip_two_objects.mp4"):
                clip = row["clip"] = "clip_two_objects.mp4"
        report.append(row)
        scene.renderer.close()
    (out / "pictures.json").write_text(json.dumps(dict(note="Scenes written by the tuned v1 adapter that pass checker v1 stages 1 to 3. Cosmetic pictures: a real shape is drawn where the mesh table has one; the physics and every check use the boxes.",
                                                       answers=args.answers, pictures=report, clip=clip), indent=1) + "\n")
    print(json.dumps(dict(pictures=len(report), with_a_real_shape=sum(bool(r["real_shapes"]) for r in report), clip=clip)))


if __name__ == "__main__":
    main()
