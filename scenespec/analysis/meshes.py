"""Real 3D shapes for pictures and clips. Cosmetic: the spec format, the compiler, the checker and every score stay as
they are, and no scoring path imports this module. A scene is built by the usual compiler (build_scene_spec) and a
mesh geom is added to the object's body afterwards.

  looks (default)   the mesh is drawn and takes no part in contact and adds no mass; the box stays the collision
                    shape and is hidden. Physics is the physics of the box scene.
  physical          the mesh's convex hull is the collision shape and the box stops colliding. For demo clips only.

The table scenespec/data/mesh_table_v0.json maps an object name to a mesh; a name without a close match stays a box.
Scale: the mesh's bounding-box sides and the predicted box's sides are sorted, each mesh axis is put on the box axis
of the same rank and scaled so the two boxes are equal. If one axis needs more than MAX_STRETCH times the scale of
another, the scene keeps its box.

    python -m scenespec.analysis.meshes --prepare <folder of downloaded meshes>      # writes the meshes the table uses
    python -m scenespec.analysis.meshes --sheet scenespec/media/mesh_sheet_v0.png     # 12 dev scenes, box beside mesh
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
TABLE = ROOT / "scenespec" / "data" / "mesh_table_v0.json"
MESH_DIR = ROOT / "scenespec" / "media" / "meshes_v0"
MAX_STRETCH = 1.5
MESH_GEOM = "obj_mesh_geom"


def read_mesh(path):
    """(vertices [n, 3], faces [m, 3]) of a binary STL or an OBJ file."""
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
    """(vertices, faces) of the mesh for `name`, scaled axis by axis to a box of `box_size`, or None when the name has
    no mesh, the mesh file is not on disk, or the stretch rule keeps the box."""
    entry = table()["names"].get(name)
    path = MESH_DIR / entry["file"] if entry else None
    if not entry or not path.exists():
        return None
    vertices, faces = read_mesh(path)
    extent, box = vertices.max(0) - vertices.min(0), np.asarray(box_size, float)
    mesh_rank, box_rank = np.argsort(-extent), np.argsort(-box)
    scale = box[box_rank] / extent[mesh_rank]
    if scale.max() / scale.min() > MAX_STRETCH:
        return None
    out = np.zeros_like(vertices)
    for m, b, s in zip(mesh_rank, box_rank, scale):
        out[:, b] = vertices[:, m] * s
    permutation = np.zeros((3, 3))
    permutation[box_rank, mesh_rank] = 1
    if np.linalg.det(permutation) < 0:          # an odd swap of axes mirrors the mesh: turn it back with one more flip
        out[:, box_rank[1]] *= -1
    if entry.get("upside_down"):          # half a turn about the box's longest axis
        out[:, box_rank[1]] *= -1
        out[:, box_rank[2]] *= -1
    return out, faces


def build(spec, task, menagerie, mode="looks"):
    """(compiled model, whether a mesh is in it). Without a fitting mesh the model is the plain box scene."""
    scene = build_scene_spec(spec, menagerie)
    box = next(g for g in scene.body(OBJECT_BODY).geoms if g.name == OBJECT_GEOM)
    mesh = fitted(task["object_name"], 2 * np.asarray(box.size, float))
    if mesh is None:
        return scene.compile(), False
    vertices, faces = mesh
    asset = scene.add_mesh(name="obj_mesh")
    asset.uservert, asset.userface = vertices.astype(np.float32).ravel().tolist(), faces.astype(np.int32).ravel().tolist()
    asset.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    geom = scene.body(OBJECT_BODY).add_geom(name=MESH_GEOM, type=mujoco.mjtGeom.mjGEOM_MESH, meshname="obj_mesh", pos=list(box.pos), quat=list(box.quat), rgba=list(box.rgba))
    geom.mass = 0.0          # the box keeps the object's mass and inertia in both modes
    if mode == "physical":
        geom.contype, geom.conaffinity, geom.friction, geom.condim = box.contype, box.conaffinity, list(box.friction), box.condim
        box.contype = box.conaffinity = 0
    else:
        geom.contype = geom.conaffinity = 0
    box.rgba = [*list(box.rgba)[:3], 0.0]          # hidden; still the collision shape in looks mode
    return scene.compile(), True


def prepare(folder):
    """Write the table's meshes into MESH_DIR from a folder of downloaded source meshes."""
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for name, entry in table()["names"].items():
        vertices, faces = aligned(*read_mesh(Path(folder) / entry["raw"]))
        write_stl(MESH_DIR / entry["file"], vertices, faces)
        print(name, entry["file"], len(faces), "faces, sides cm", np.round(100 * np.sort(vertices.max(0) - vertices.min(0))[::-1], 1).tolist())


def sheet(out, menagerie, count=12):
    """Contact sheet: `count` dev scenes of the official method, the box version beside the mesh version."""
    from PIL import Image, ImageDraw, ImageFont      # noqa: PLC0415 - drawing only

    from scenespec.analysis import look      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    data = ROOT / "scenespec" / "data"
    tasks = [json.loads(line) for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (data / file).read_text().splitlines() if line.strip()]
    answers = json.loads((ROOT / "scenespec/results/self_splice_v3u_picks.json").read_text())["v3u, rule version: splice with chain"]
    order = sorted(tasks, key=lambda t: hashlib.sha256(f"mesh_sheet_v0:{t['id']}".encode()).hexdigest())
    chosen, names = [], set()
    for task in order:          # hash order, one task per object name, answers that parse as a scene
        if task["object_name"] in names or len(chosen) == count:
            continue
        try:
            chosen.append((task, parse_spec(answers[task["id"]])))
            names.add(task["object_name"])
        except SpecError:
            continue
    font, small = ImageFont.truetype(look.FONT, 22), ImageFont.truetype(look.FONT, 17)
    cell_w, cell_h, label = look.WIDTH // 2, look.HEIGHT // 2, 58
    page = Image.new("RGB", (4 * cell_w + 3 * 12 + 24, 6 * (cell_h + label) + 70), (250, 250, 248))
    draw, report = ImageDraw.Draw(page), []
    draw.text((12, 14), "Each pair: the box the model wrote (left) and a real shape scaled to that box (right). Same scene, same camera.", font=small, fill=(40, 40, 40))
    for k, (task, spec) in enumerate(chosen):
        pictures, used = [], False
        for mode in (None, "looks"):
            scene = look.Scene(spec, task, menagerie, mesh=mode)
            scene.shape, used = "box", scene.has_mesh          # the left picture is the plain box; without a mesh the right one is too
            (ox, oy), (tx, ty) = spec.object.xy_m, spec.target.xy_m          # a closer camera than the page's, the same for both pictures
            scene.cam.lookat[:] = (0.7 * ox + 0.3 * tx, 0.7 * oy + 0.3 * ty, 0.06)
            scene.cam.distance = 0.5
            scene.overlay = (np.zeros((look.HEIGHT, look.WIDTH, 3), np.float32), np.zeros((look.HEIGHT, look.WIDTH, 1), np.float32))          # no caption inside the small picture
            pictures.append(Image.fromarray(scene.still()).resize((cell_w, cell_h), Image.LANCZOS))
            scene.close()
        x, y = 12 + (k % 2) * (2 * cell_w + 24), 50 + (k // 2) * (cell_h + label)
        page.paste(pictures[0], (x, y))
        page.paste(pictures[1], (x + cell_w + 6, y))
        size = " x ".join(f"{100 * v:.1f}" for v in spec.object.size_m)
        entry = table()["names"].get(task["object_name"])
        why = "mesh: " + entry["object"] if used else ("no close mesh: stays a box" if not entry else "stretch over 1.5: stays a box")
        draw.text((x, y + cell_h + 4), f"{task['contract']['object']}  ({task['object_name']})   {size} cm", font=font, fill=(20, 20, 20))
        draw.text((x, y + cell_h + 31), f"{task['id']}   {why}", font=small, fill=(30, 110, 60) if used else (150, 60, 40))
        report.append(dict(id=task["id"], object_name=task["object_name"], phrase=task["contract"]["object"], size_cm=[round(100 * v, 1) for v in spec.object.size_m], mesh=entry["object"] if used else None, note=why))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    page.save(out, optimize=True)
    Path(out).with_suffix(".json").write_text(json.dumps(dict(rule="SHA-256 of 'mesh_sheet_v0:<task id>' over the 257 dev tasks, in hash order, one task per object name, the first 12 whose official answer parses as a scene",
                                                               with_mesh=sum(r["mesh"] is not None for r in report), scenes=report), indent=1) + "\n")
    print(json.dumps(dict(sheet=str(out), with_mesh=sum(r["mesh"] is not None for r in report), of=len(report))))
    for r in report:
        print(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", default="")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    if args.prepare:
        prepare(args.prepare)
    if args.sheet:
        sheet(args.sheet, Path(args.menagerie))


if __name__ == "__main__":
    main()
