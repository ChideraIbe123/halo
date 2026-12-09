"""The shape library for pictures: find a real shape for an object phrase and draw it inside the object's box.

Looks only: the shape is scaled to the predicted box and has no mass and no collisions; the box does the physics and
every check. Source of the shapes: nvidia/USDCraft-10K (Apache 2.0, arXiv 2610.11322), converted on Modal and kept in
a private Hugging Face dataset repo. No shape file is kept on a machine without SCENESPEC_SHAPE_DIR (the Modal
volume folder): there the lookup still works, from the small index, and drawing falls back to the earlier meshes.

    from scenespec.library import shapes
    row = shapes.lookup("coffee mug", box_size=(0.09, 0.08, 0.10))          # an index row, or None
    model, source, legend_rgb = shapes.build(spec, task, menagerie)          # v0 scene: library shape, else mesh table, else box
    shapes.attach(scene, body_name, box_geom, "coffee mug")                  # any MjSpec body with a box geom (multi-object scenes)
"""
import itertools
import json
import os
import re
from pathlib import Path

import numpy as np

INDEX = Path(__file__).with_name("index_v0.json")
REPO = "Chidera123/shapes-private"
VOLUME_DIR = "/mnt/halo/library"
SHORT_TITLE = 5                  # a title of more words reads as a description, and its last word often names a part
MAX_STRETCH = 2.0                # as scenespec/analysis/meshes.py: more stretch than this and the shape is not used
UPRIGHT_SLACK = 1.25             # the shape stays upright when that costs at most this much more stretch than the best turn
TINT_DISTANCE = 0.35             # a named colour further than this from the shape's main colour replaces the main colour
DROP = {"small", "large", "big", "little", "tiny", "mini", "toy", "plastic", "metal", "wooden", "glass", "empty", "full", "the", "a", "an", "of",
        "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "grey", "gray", "silver", "gold"}
SAME = {"mug": "cup"}          # words drawn as the same thing
# Categories whose head word names a different thing than the phrase does (found on review of the contact sheet,
# 2026-12-07): a knife block is not a toy block, a towel bar is not a candy bar, a tape measure is not a roll of tape.
REJECT = {"block": {"knife block", "concrete masonry block"}, "bar": {"towel bar", "crowbar"}, "tape": {"tape measure"}, "can": {"watering can"}, "cup": {"trophy cup"}, "glasses": {"binocular"},
          "glass": {"binocular"}, "magnet": {"kitchen timer"}, "torch": {"welding torch"}}
PLAIN = {"box", "cube", "container", "package", "carton", "crate", "object", "item", "thing", "piece", "part"}          # a plain box is the right picture for these
_rows = None


def words(text):
    out = []
    for w in re.sub(r"[^a-z0-9 ]", " ", text.lower().replace("-", " ")).split():
        w = w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        out.append(w)
    return out


def rows():
    global _rows
    if _rows is None:
        _rows = json.loads(INDEX.read_text())["objects"] if INDEX.exists() else []
        for r in _rows:
            r["_category"], r["_title"] = words(r["category"]), words(r["title"])
            r["_clause"] = words(r["prompt"].split(",")[0])
    return _rows


def stretch(extents, box, upright_only=False):
    """(least stretch, axis map) to put a shape with these extents (x, y, z; z up) into a box (length, width, height).
    The map sends shape axis m to box axis map[m]. The shape stays upright unless a turn needs much less stretch;
    with `upright_only` it always stays upright (its resting pose), however much stretch that needs."""
    e, b = np.maximum(np.asarray(extents, float), 1e-4), np.maximum(np.asarray(box, float), 1e-4)
    best, upright = None, None
    for perm in itertools.permutations(range(3)):
        s = b[list(perm)] / e
        value = float(s.max() / s.min())
        if best is None or value < best[0]:
            best = (value, perm)
        if perm[2] == 2 and (upright is None or value < upright[0]):
            upright = (value, perm)
    return upright if upright_only or upright[0] <= UPRIGHT_SLACK * best[0] else best


def tier(phrase_words, row):
    """How well a phrase names a library object: 5 the category itself, 4 a category with the same head word, 3 a title
    with the same head word; 0 no match. (A match on the description alone gave wrong shapes on review and is not used.)"""
    p = [SAME.get(w, w) for w in phrase_words]
    cat, title, clause = ([SAME.get(w, w) for w in row[k]] for k in ("_category", "_title", "_clause"))
    if not p:
        return 0
    if " ".join(row["_category"]) in REJECT.get(p[-1], ()):
        return 0
    if p == cat:
        return 5
    if p[-1] == cat[-1] and set(p) <= set(cat) | set(title):
        return 4
    if title and len(title) <= SHORT_TITLE and p[-1] == title[-1] and set(p) <= set(cat) | set(title):          # a long title is a description
        return 3
    return 0


def lookup(phrase, box_size=None, max_stretch=MAX_STRETCH, upright_only=False):
    """The best library object for an object phrase, or None when nothing is close. Category and title words first,
    then the description; among equal matches the variant that needs the least stretch to fill `box_size`
    (length, width, height in metres). With a box, an object that needs more than `max_stretch` is not returned."""
    p = [w for w in words(phrase) if w not in DROP]
    if not p or p[-1] in PLAIN:
        return None
    scored = [(tier(p, r), r) for r in rows()]
    for level in (5, 4, 3):
        found = [r for t, r in scored if t == level]
        if not found:
            continue
        if level == 4:          # the category closest to the phrase: fewest words beyond it
            least = min(len(r["_category"]) for r in found)
            found = [r for r in found if len(r["_category"]) == least]
        if box_size is None:
            return found[0]
        best = min(found, key=lambda r: stretch(r["size_m"], box_size, upright_only)[0])
        if stretch(best["size_m"], box_size, upright_only)[0] <= max_stretch:
            return dict(best, match_level=level)
    return None


def resting_row(phrase, entry_box, other_boxes=()):
    """The video v11 rule: one library variant for a phrase, chosen from the entry's box, only of the same kind of object
    (match level 4 or 5) and only if it fills every box given in its resting pose (no turn onto a side or an end);
    None means the plain box on every side."""
    row = lookup(phrase, entry_box, upright_only=True)
    if not row or row.get("match_level", 0) < 4:
        return None
    if not all(isinstance(b, (list, tuple)) and len(b) == 3 and stretch(row["size_m"], b, upright_only=True)[0] <= MAX_STRETCH for b in other_boxes):
        return None
    return row


def shape_dir():
    """Where shape files may be kept: SCENESPEC_SHAPE_DIR, else the Modal volume folder when it exists, else nowhere."""
    folder = os.environ.get("SCENESPEC_SHAPE_DIR") or (VOLUME_DIR if Path(VOLUME_DIR).exists() else "")
    return Path(folder) if folder else None


def fetch(row):
    """The .npz of an object: from the shape folder, else downloaded there from the private repo; None where no shape
    folder is set (nothing from the set is stored on such a machine)."""
    folder = shape_dir()
    if folder is None:
        return None
    path = folder / row["mesh"]
    if not path.exists():
        from huggingface_hub import hf_hub_download      # noqa: PLC0415 - only a machine that draws shapes needs it

        try:
            hf_hub_download(REPO, row["mesh"], repo_type="dataset", local_dir=folder)
        except Exception:      # noqa: BLE001 - no shape: the caller falls back
            return None
    return path if path.exists() else None


def fitted(row, box_size, upright_only=False):
    """(vertices in the box frame, faces, group per face, group colours) of the shape scaled axis by axis to fill the box, or None."""
    path = fetch(row)
    if path is None:
        return None
    d = np.load(path)
    v, f, g, rgb = d["v"].astype(float), d["f"], d["g"], d["rgb"].astype(float)
    low, high = v.min(0), v.max(0)
    value, perm = stretch(high - low, box_size, upright_only)
    if value > MAX_STRETCH:
        return None
    v = v - (low + high) / 2
    out = np.zeros_like(v)
    scale = np.maximum(np.asarray(box_size, float), 1e-4)[list(perm)] / np.maximum(high - low, 1e-4)
    for m in range(3):
        out[:, perm[m]] = v[:, m] * scale[m]
    parity = sum(perm[i] > perm[j] for i in range(3) for j in range(i + 1, 3)) % 2
    if parity:          # an odd swap of axes mirrors the shape: one flip of a level axis turns it back
        out[:, next(a for a in (0, 1) if a != perm[2] or True)] *= -1
    return out, f, g, rgb


def attach(scene, body, box, phrase, named_rgb=None, prefix=None, row=None):
    """Draw the library shape for `phrase` on an MjSpec body in place of its box geom (which stays the collision shape,
    hidden). Returns dict(row, geoms=[(geom name, rgb)]) or None when the library has no close shape. A given `row`
    (from resting_row) is drawn in its resting pose instead of looking one up."""
    import mujoco      # noqa: PLC0415

    size = 2 * np.asarray(box.size, float)
    upright = row is not None
    row = row if upright else lookup(phrase, size)
    mesh = fitted(row, size, upright_only=upright) if row else None
    if mesh is None:
        return None
    v, f, g, rgb = mesh
    rgb = rgb.copy()
    if named_rgb is not None:
        main = int(np.argmax([np.sum(g == k) for k in range(len(rgb))]))
        if float(np.linalg.norm(rgb[main] - np.asarray(named_rgb, float))) > TINT_DISTANCE:
            rgb[main] = named_rgb
    prefix = prefix or body
    geoms = []
    for k in range(len(rgb)):
        faces = f[g == k]
        if len(faces) < 4:
            continue
        used, local = np.unique(faces, return_inverse=True)
        asset = scene.add_mesh(name=f"{prefix}_shape{k}")
        asset.uservert, asset.userface = v[used].astype(np.float32).ravel().tolist(), local.reshape(-1, 3).astype(np.int32).ravel().tolist()
        asset.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        geom = scene.body(body).add_geom(name=f"{prefix}_shape{k}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{prefix}_shape{k}", pos=list(box.pos), quat=list(box.quat), rgba=[*rgb[k], 1.0])
        geom.mass, geom.contype, geom.conaffinity = 0.0, 0, 0
        geoms.append((f"{prefix}_shape{k}_geom", tuple(float(x) for x in rgb[k])))
    if not geoms:
        return None
    box.rgba = [*list(box.rgba)[:3], 0.0]
    return dict(row={k: v for k, v in row.items() if not k.startswith("_")}, geoms=geoms)


def build(spec, task, menagerie, named_rgb=None, pinned=False, row=None):
    """(compiled model, source, shape) for a v0 scene: source is "library", "mesh table" or "box"; shape is the
    attach() result for a library shape. With `pinned` (the video v11 rule) only `row` is drawn, in its resting
    pose, and otherwise the plain box: no other lookup and no mesh table."""
    from scenespec.analysis import meshes      # noqa: PLC0415 - needs mujoco
    from scenespec.compile import OBJECT_BODY, OBJECT_GEOM, build_scene, build_scene_spec      # noqa: PLC0415

    if pinned:
        if row is not None:
            scene = build_scene_spec(spec, menagerie)
            box = next(g for g in scene.body(OBJECT_BODY).geoms if g.name == OBJECT_GEOM)
            try:
                shape = attach(scene, OBJECT_BODY, box, task["contract"]["object"], named_rgb, prefix="obj", row=row)
                if shape:
                    return scene.compile(), "library", shape
            except Exception:      # noqa: BLE001 - a shape that will not compile is not used
                pass
        return build_scene(spec, menagerie), "box", None

    for phrase in (task["contract"]["object"],):          # the phrase as the sentence gives it; the bare head noun alone is not tried (it matched other things)
        scene = build_scene_spec(spec, menagerie)
        box = next(g for g in scene.body(OBJECT_BODY).geoms if g.name == OBJECT_GEOM)
        try:
            shape = attach(scene, OBJECT_BODY, box, phrase, named_rgb, prefix="obj")
            if shape:
                return scene.compile(), "library", shape
        except Exception:      # noqa: BLE001 - a shape that will not compile is not used
            pass
    model, used = meshes.build(spec, task, menagerie, "looks", named_rgb)
    return model, "mesh table" if used else "box", None
