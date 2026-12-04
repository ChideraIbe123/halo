"""Real 3D shapes for pictures and clips. Cosmetic: the spec format, the compiler, the checker and every score stay as
they are, and no scoring path imports this module. A scene is built by the usual compiler (build_scene_spec) and a
mesh geom is added to the object's body afterwards.

  looks (default)   the mesh is drawn and takes no part in contact and adds no mass; the box stays the collision
                    shape and is hidden. Physics is the physics of the box scene.
  physical          the mesh's convex hull is the collision shape and the box stops colliding. For demo clips only.

The table scenespec/data/mesh_table_v1.json maps an object name to a mesh and its texture image; a name without a
close match stays a box. Sources: YCB, Google Scanned Objects, and the LVIS-labelled part of Objaverse (CC BY and CC0
objects only; id, licence and author of each are in the table). The files are written by scenespec/analysis/mesh_prepare.py.
A textured mesh is drawn with its own texture, unless the sentence names a colour the mesh does not show: then the
texture is left out and the mesh takes the named colour (build, TINT_DISTANCE). (mesh_table_v0.json
and the first sheet are kept as they were made: geometry only, 15 names.)
Scale: the mesh's bounding-box sides and the predicted box's sides are sorted, each mesh axis is put on the box axis
of the same rank and scaled so the two boxes are equal. If one axis needs more than MAX_STRETCH times the scale of
another, the scene keeps its box.

    python -m scenespec.analysis.meshes --sheet scenespec/media/mesh_sheet_v1.png     # 24 dev scenes: box, mesh, wide view
    python -m scenespec.analysis.meshes --thumbs <folder>                              # one picture per mesh in the table
"""
import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import mujoco
import numpy as np

from scenespec.compile import OBJECT_BODY, OBJECT_GEOM, build_scene_spec

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "scenespec" / "data" / "mesh_table_v1.json"
MESH_DIR = ROOT / "scenespec" / "media" / "meshes_v1"
MAX_STRETCH = 2.0
MESH_GEOM = "obj_mesh_geom"


def read_mesh(path):
    """(vertices [n, 3], faces [m, 3]) of a binary STL or an OBJ file (positions only)."""
    path = Path(path)
    if path.suffix.lower() == ".stl":
        data = path.read_bytes()
        (count,) = struct.unpack("<I", data[80:84])
        tri = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=count, offset=84)["v"].reshape(-1, 3).astype(np.float64)
        vertices, inverse = np.unique(np.round(tri, 7), axis=0, return_inverse=True)
        return vertices, inverse.reshape(-1, 3)
    vertices, faces = [], []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            corner = [int(p.split("/")[0]) - 1 for p in line.split()[1:]]
            faces += [[corner[0], corner[k], corner[k + 1]] for k in range(1, len(corner) - 1)]
    return np.array(vertices, float), np.array(faces, int)


def read_textured(path):
    """(vertices, faces, uv) of an OBJ written by mesh_prepare: vertex k and texture coordinate k belong together."""
    v, vt, faces = [], [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            faces.append([int(p.split("/")[0]) - 1 for p in line.split()[1:4]])
    return np.array(v, float), np.array(faces, int), np.array(vt, float)


def write_stl(path, vertices, faces):
    tri = vertices[faces].astype("<f4")
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    out = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    out["n"], out["v"] = normal, tri
    Path(path).write_bytes(b"scenespec mesh".ljust(80, b" ") + struct.pack("<I", len(tri)) + out.tobytes())


def aligned(vertices, faces):
    """The mesh turned onto its own principal axes and centred on its bounding box, so its bounding box is tight."""
    centred = vertices - vertices.mean(0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    if np.linalg.det(axes) < 0:
        axes[2] *= -1
    turned = centred @ axes.T
    return turned - (turned.max(0) + turned.min(0)) / 2, faces


def table():
    return json.loads(TABLE.read_text())


def fitted(name, box_size):
    """(vertices, faces, uv, texture file) of the mesh for `name`, scaled axis by axis to a box of `box_size`, or None
    when the name has no mesh, the mesh file is not on disk, or the stretch rule keeps the box."""
    entry = table()["names"].get(name)
    path = MESH_DIR / entry["file"] if entry else None
    if not entry or not path.exists():
        return None
    vertices, faces, uv = read_textured(path)
    extent, box = vertices.max(0) - vertices.min(0), np.asarray(box_size, float)
    mesh_rank, box_rank = np.argsort(-extent), np.argsort(-box)
    scale = box[box_rank] / extent[mesh_rank]
    if entry.get("upright"):          # a thing that stands: its longest axis goes on the box's vertical axis when the stretch rule allows it
        flat = sorted((0, 1), key=lambda k: -box[k])
        standing = np.array([2, *flat])
        if (box[standing] / extent[mesh_rank]).max() / (box[standing] / extent[mesh_rank]).min() <= MAX_STRETCH:
            box_rank, scale = standing, box[standing] / extent[mesh_rank]
    if scale.max() / scale.min() > MAX_STRETCH:
        return None
    out = np.zeros_like(vertices)
    for m, b, s in zip(mesh_rank, box_rank, scale):
        out[:, b] = vertices[:, m] * s
    permutation = np.zeros((3, 3))
    permutation[box_rank, mesh_rank] = 1
    if np.linalg.det(permutation) < 0:          # an odd swap of axes mirrors the mesh: turn it back with one more flip
        out[:, box_rank[1]] *= -1
    if entry.get("upside_down"):          # half a turn about the axis the mesh's longest side lies on
        out[:, box_rank[1]] *= -1
        out[:, box_rank[2]] *= -1
    if entry.get("end_to_end"):          # half a turn that swaps the two ends of the longest side
        out[:, box_rank[0]] *= -1
        out[:, box_rank[1]] *= -1
    return out, faces, uv, path.with_suffix(".png")


TINT_DISTANCE = 0.35          # RGB distance (0 to 1 a channel) between the named colour and the mesh's shown colour above which the texture is dropped


def shown_colour(image, vertices, faces, uv):
    """The mean colour (RGB, 0 to 1) the mesh shows: its texture read at the middle of every face, weighted by the
    face's area."""
    from PIL import Image      # noqa: PLC0415 - drawing only

    pixels = np.asarray(Image.open(image).convert("RGB"), float) / 255.0
    rows, cols = pixels.shape[:2]
    middle = uv[faces].mean(1) % 1.0
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    colour = pixels[np.minimum(((1.0 - middle[:, 1]) * rows).astype(int), rows - 1), np.minimum((middle[:, 0] * cols).astype(int), cols - 1)]
    return (colour * area[:, None]).sum(0) / max(area.sum(), 1e-12)


def mesh_colour(name):
    """The colour the textured mesh for `name` shows (shown_colour), for a legend swatch."""
    entry = table()["names"][name]
    vertices, faces, uv = read_textured(MESH_DIR / entry["file"])
    return tuple(float(v) for v in shown_colour((MESH_DIR / entry["file"]).with_suffix(".png"), vertices, faces, uv))


def build(spec, task, menagerie, mode="looks", named_rgb=None):
    """(compiled model, whether a mesh is in it). Without a fitting mesh the model is the plain box scene. `named_rgb`
    is the colour the sentence names for the object, if it names one: when the mesh's shown colour is further than
    TINT_DISTANCE from it, the texture is left out and the mesh is one plain colour (set by the caller)."""
    scene = build_scene_spec(spec, menagerie)
    box = next(g for g in scene.body(OBJECT_BODY).geoms if g.name == OBJECT_GEOM)
    mesh = fitted(task["object_name"], 2 * np.asarray(box.size, float))
    if mesh is None:
        return scene.compile(), False
    vertices, faces, uv, image = mesh
    asset = scene.add_mesh(name="obj_mesh")
    asset.uservert, asset.userface = vertices.astype(np.float32).ravel().tolist(), faces.astype(np.int32).ravel().tolist()
    asset.usertexcoord = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]).astype(np.float32).ravel().tolist()          # image rows run downwards
    textured = named_rgb is None or float(np.linalg.norm(shown_colour(image, vertices, faces, uv) - np.asarray(named_rgb, float))) <= TINT_DISTANCE
    if textured:
        scene.add_texture(name="obj_mesh_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(image))
        material = scene.add_material(name="obj_mesh_mat")
        textures = list(material.textures)
        textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "obj_mesh_tex"
        material.textures = textures
    asset.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    geom = scene.body(OBJECT_BODY).add_geom(name=MESH_GEOM, type=mujoco.mjtGeom.mjGEOM_MESH, meshname="obj_mesh", pos=list(box.pos), quat=list(box.quat), rgba=[1, 1, 1, 1], **(dict(material="obj_mesh_mat") if textured else {}))
    geom.mass = 0.0          # the box keeps the object's mass and inertia in both modes
    if mode == "physical":
        geom.contype, geom.conaffinity, geom.friction, geom.condim = box.contype, box.conaffinity, list(box.friction), box.condim
        box.contype = box.conaffinity = 0
    else:
        geom.contype = geom.conaffinity = 0
    box.rgba = [*list(box.rgba)[:3], 0.0]          # hidden; still the collision shape in looks mode
    return scene.compile(), True


def thumbs(folder, menagerie=None, names=None):
    """One picture per mesh in the table, two views side by side, for looking at a mesh before it is used."""
    from PIL import Image      # noqa: PLC0415 - drawing only

    Path(folder).mkdir(parents=True, exist_ok=True)
    for name, entry in table()["names"].items():
        path = MESH_DIR / entry["file"]
        if (names and name not in names) or not path.exists():
            continue
        vertices, faces, uv = read_textured(path)
        vertices = vertices / (vertices.max(0) - vertices.min(0)).max()
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.55, 0.55, 0.55], [0.6, 0.6, 0.6]
        asset = spec.add_mesh(name="m")
        asset.uservert, asset.userface = vertices.astype(np.float32).ravel().tolist(), faces.astype(np.int32).ravel().tolist()
        asset.usertexcoord = np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]).astype(np.float32).ravel().tolist()
        spec.add_texture(name="t", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(path.with_suffix(".png")))
        material = spec.add_material(name="mat")
        textures = list(material.textures)
        textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "t"
        material.textures = textures
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="m", material="mat")
        model = spec.compile()
        model.vis.map.znear = 0.01
        data, renderer, views = mujoco.MjData(model), mujoco.Renderer(model, 240, 320), []
        mujoco.mj_forward(model, data)
        for azimuth, elevation in ((140, -35), (-50, -20)):
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = 0, 1.6, azimuth, elevation
            renderer.update_scene(data, cam)
            frame = renderer.render().astype(np.float32)
            views.append(np.where(frame.sum(2, keepdims=True) == 0, 235.0, frame).astype(np.uint8))
        renderer.close()
        Image.fromarray(np.hstack(views)).save(Path(folder) / f"{name}.jpg", quality=85)


SHEET_RULE = "SHA-256 of 'mesh_sheet_v1:<task id>' over the 257 dev tasks, in hash order, one task per object name, the first 24 whose official answer parses as a scene"
FILL = 0.5          # the object's longest side as a share of the close picture's width


def sheet(out, menagerie, count=24):
    """Contact sheet: `count` dev scenes of the official method. Per scene: the box close up, the mesh close up from
    the same camera, and the wide view of the mesh scene."""
    from PIL import Image, ImageDraw, ImageFont      # noqa: PLC0415 - drawing only

    from scenespec.analysis import look      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    data = ROOT / "scenespec" / "data"
    tasks = [json.loads(line) for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (data / file).read_text().splitlines() if line.strip()]
    answers = json.loads((ROOT / "scenespec/results/self_splice_v3u_picks.json").read_text())["v3u, rule version: splice with chain"]
    order = sorted(tasks, key=lambda t: hashlib.sha256(f"mesh_sheet_v1:{t['id']}".encode()).hexdigest())
    chosen, names = [], set()
    for task in order:
        if task["object_name"] in names or len(chosen) == count:
            continue
        try:
            chosen.append((task, parse_spec(answers[task["id"]])))
            names.add(task["object_name"])
        except SpecError:
            continue
    font, small = ImageFont.truetype(look.FONT, 22), ImageFont.truetype(look.FONT, 17)
    cell_w, cell_h, label, gap = look.WIDTH // 2, look.HEIGHT // 2, 58, 6
    block = 3 * cell_w + 2 * gap
    page = Image.new("RGB", (2 * block + 24 + 24, (count // 2) * (cell_h + label) + 70), (250, 250, 248))
    draw, report = ImageDraw.Draw(page), []
    draw.text((12, 14), "Each scene: the box the model wrote, close up; a real shape scaled to that box, same camera; the wide view. The physics and the score use the box.", font=small, fill=(40, 40, 40))
    blank = (np.zeros((look.HEIGHT, look.WIDTH, 3), np.float32), np.zeros((look.HEIGHT, look.WIDTH, 1), np.float32))          # no caption inside a small picture
    tan_half_width = np.tan(np.radians(45.0) / 2) * look.WIDTH / look.HEIGHT          # the renderer's default vertical field of view is 45 degrees
    for k, (task, spec) in enumerate(chosen):
        pictures, used = [], False
        for mode, close in ((None, True), ("looks", True), ("looks", False)):
            scene = look.Scene(spec, task, menagerie, mesh=mode)
            scene.shape, used, scene.overlay = "box", scene.has_mesh, blank          # the first picture is the plain box; without a mesh the others are too
            if close:          # the longest side fills FILL of the picture width
                state = mujoco.MjData(scene.model)
                mujoco.mj_forward(scene.model, state)
                scene.model.vis.map.znear = 0.002
                scene.cam.lookat[:] = state.xpos[scene.model.body(OBJECT_BODY).id]
                scene.cam.distance = max(spec.object.size_m) / (2 * FILL * tan_half_width)
            pictures.append(Image.fromarray(scene.still()).resize((cell_w, cell_h), Image.LANCZOS))
            scene.close()
        x, y = 12 + (k % 2) * (block + 24), 50 + (k // 2) * (cell_h + label)
        for j, picture in enumerate(pictures):
            page.paste(picture, (x + j * (cell_w + gap), y))
        size = " x ".join(f"{100 * v:.1f}" for v in spec.object.size_m)
        entry = table()["names"].get(task["object_name"])
        why = f"mesh: {entry['object']} ({entry['source']})" if used else ("no close mesh: stays a box" if not entry else f"stretch over {MAX_STRETCH:g}: stays a box")
        draw.text((x, y + cell_h + 4), f"{task['contract']['object']}  ({task['object_name']})   {size} cm", font=font, fill=(20, 20, 20))
        draw.text((x, y + cell_h + 31), f"{task['id']}   {why}"[:95], font=small, fill=(30, 110, 60) if used else (150, 60, 40))
        report.append(dict(id=task["id"], object_name=task["object_name"], phrase=task["contract"]["object"], size_cm=[round(100 * v, 1) for v in spec.object.size_m], mesh=entry["object"] if used else None,
                           source=entry["source"] if used else None, note=why))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    page.save(out, optimize=True)
    Path(out).with_suffix(".json").write_text(json.dumps(dict(rule=SHEET_RULE, close_camera=f"looks at the object; distance set so the object's longest side is {FILL} of the picture width",
                                                               with_mesh=sum(r["mesh"] is not None for r in report), scenes=report), indent=1) + "\n")
    print(json.dumps(dict(sheet=str(out), with_mesh=sum(r["mesh"] is not None for r in report), of=len(report))))
    for r in report:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thumbs", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    if args.thumbs:
        thumbs(args.thumbs, Path(args.menagerie))
    if args.sheet:
        sheet(args.sheet, Path(args.menagerie))


if __name__ == "__main__":
    main()
