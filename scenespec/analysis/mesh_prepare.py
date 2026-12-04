"""Turn downloaded source meshes into the textured files the mesh table uses (scenespec/data/mesh_table_v1.json).
Cosmetic, for pictures only; nothing that scores imports this. Needs trimesh, pillow and (for heavy meshes) pymeshlab,
which the scoring environment does not have.

Each mesh: all parts joined into one mesh with one texture image (trimesh packs several materials into one atlas),
reduced to at most MAX_FACES faces when heavier, turned onto its principal axes and centred, written as an OBJ with
texture coordinates and a PNG of at most MAX_TEXTURE pixels a side.

    python -m scenespec.analysis.mesh_prepare --raw <folder of downloads> [--only name,name]
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / "scenespec" / "data" / "mesh_table_v1.json"
MESH_DIR = ROOT / "scenespec" / "media" / "meshes_v1"
MAX_FACES, MAX_TEXTURE = 20000, 1024


def textured(mesh):
    """(vertices, faces, uv, RGB image) of a trimesh mesh; a mesh with a plain colour gets a one-colour image."""
    visual = mesh.visual
    if not hasattr(visual, "uv") or visual.uv is None:
        visual = visual.to_texture()
    material = visual.material
    image = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    uv = np.asarray(visual.uv, float)
    if image is None:
        colour = getattr(material, "baseColorFactor", None)
        if colour is None:
            colour = getattr(material, "main_color", [200, 200, 200, 255])
        colour = np.asarray(colour, float)
        colour = colour * 255 if colour.max() <= 1.0 else colour
        image, uv = Image.new("RGB", (4, 4), tuple(int(v) for v in colour[:3])), np.full((len(mesh.vertices), 2), 0.5)
    return np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int), uv, image.convert("RGB")


def load(path):
    scene = trimesh.load(path, force="scene", process=False)
    return textured(scene.to_mesh())


def reduce(vertices, faces, uv, image, target):
    """Fewer faces with the texture kept (quadric edge collapse with texture, MeshLab)."""
    import pymeshlab      # noqa: PLC0415 - only for heavy meshes

    with tempfile.TemporaryDirectory() as tmp:
        write(Path(tmp) / "in.obj", vertices, faces, uv, image, mtl=True)
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(str(Path(tmp) / "in.obj"))
        ms.meshing_decimation_quadric_edge_collapse_with_texture(targetfacenum=target, preserveboundary=True)
        ms.save_current_mesh(str(Path(tmp) / "out.obj"), save_textures=False)
        return read(Path(tmp) / "out.obj") + (image,)


def aligned(vertices):
    centred = vertices - vertices.mean(0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    if np.linalg.det(axes) < 0:
        axes[2] *= -1
    turned = centred @ axes.T
    return turned - (turned.max(0) + turned.min(0)) / 2


def write(path, vertices, faces, uv, image, mtl=False):
    path = Path(path)
    lines = [f"mtllib {path.stem}.mtl", "usemtl m"] if mtl else []
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices] + [f"vt {u:.6f} {v:.6f}" for u, v in uv]
    lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in faces + 1]
    path.write_text("\n".join(lines) + "\n")
    image.save(path.with_suffix(".png"), optimize=True)
    if mtl:
        path.with_suffix(".mtl").write_text(f"newmtl m\nmap_Kd {path.stem}.png\n")


def read(path):
    """(vertices, faces, uv) with one vertex per (position, texture coordinate) pair."""
    v, vt, corners = [], [], []
    for line in Path(path).read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            c = [tuple(int(i) - 1 if i else -1 for i in (p.split("/") + [""])[:2]) for p in line.split()[1:]]
            corners += [[c[0], c[k], c[k + 1]] for k in range(1, len(c) - 1)]
    pairs = sorted({p for tri in corners for p in tri})
    index = {p: k for k, p in enumerate(pairs)}
    v, vt = np.array(v, float), np.array(vt, float) if vt else np.zeros((1, 2))
    return v[[p[0] for p in pairs]], np.array([[index[p] for p in tri] for tri in corners], int), vt[[max(p[1], 0) for p in pairs]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    for name, entry in json.loads(TABLE.read_text())["names"].items():
        if args.only and name not in args.only.split(","):
            continue
        vertices, faces, uv, image = load(Path(args.raw) / entry["raw"])
        before = len(faces)
        if before > MAX_FACES:
            vertices, faces, uv, image = reduce(vertices, faces, uv, image, MAX_FACES)
        if max(image.size) > MAX_TEXTURE:
            image = image.resize([round(s * MAX_TEXTURE / max(image.size)) for s in image.size], Image.LANCZOS)
        vertices = aligned(vertices)
        write(MESH_DIR / entry["file"], vertices, faces, uv, image)
        sides = np.sort(vertices.max(0) - vertices.min(0))[::-1]
        print(name, entry["file"], before, "->", len(faces), "faces, side ratio", np.round(sides / sides[0], 3).tolist(), "texture", image.size)


if __name__ == "__main__":
    main()
