"""Cosmetic rendering for pictures and clips. Nothing here touches the compiler or the checker: the model is the one
build_scene returns, and only what the renderer reads is changed on it afterwards (geom colours, the headlight,
the offscreen buffer size). Colours come from colour words in the task's object and target phrases.
"""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scenespec.analysis import meshes
from scenespec.compile import OBJECT_BODY, TABLE_GEOM, TARGET_BODY, build_scene
from scenespec.controller import run_controller

WIDTH, HEIGHT = 640, 480
FONT = "/System/Library/Fonts/Helvetica.ttc"
COLOURS = {"red": (0.85, 0.16, 0.14), "orange": (0.96, 0.52, 0.10), "yellow": (0.96, 0.82, 0.14), "green": (0.20, 0.66, 0.30), "blue": (0.16, 0.40, 0.88), "purple": (0.56, 0.30, 0.78),
           "violet": (0.56, 0.30, 0.78), "pink": (0.96, 0.52, 0.70), "brown": (0.50, 0.32, 0.18), "black": (0.10, 0.10, 0.11), "white": (0.95, 0.95, 0.93), "grey": (0.55, 0.56, 0.58),
           "gray": (0.55, 0.56, 0.58), "silver": (0.76, 0.77, 0.80), "gold": (0.86, 0.68, 0.22), "golden": (0.86, 0.68, 0.22), "cyan": (0.20, 0.76, 0.84), "teal": (0.12, 0.56, 0.56),
           "maroon": (0.50, 0.10, 0.16), "beige": (0.86, 0.80, 0.66), "cream": (0.95, 0.92, 0.80), "tan": (0.80, 0.66, 0.48), "wooden": (0.66, 0.48, 0.30), "metal": (0.72, 0.73, 0.76),
           "clear": (0.80, 0.90, 0.95), "transparent": (0.80, 0.90, 0.95)}
DEFAULT_OBJECT, DEFAULT_TARGET, TABLE = (0.95, 0.55, 0.12), (0.30, 0.52, 0.62), (0.86, 0.80, 0.70)
# Display shapes by object name. The model writes a box (the only shape the scene format has) and the physics uses that
# box; the renderer draws a rounder shape inside the same box so the picture reads as the thing named.
ROUND = {"lemon", "strawberry", "avocado", "eggplant", "egg", "apple", "candy", "sweet", "toy", "doll", "pod"}
CYLINDER = {"pen", "marker", "crayon", "pencil", "chopstick", "battery", "bottle", "cup", "glass", "can", "cellar", "syringe", "microphone", "toothpaste", "marshmallow", "screwdriver", "tape"}
CAPSULE = {"carrot", "zucchini"}
SKY = np.linspace(np.array([232, 238, 245.0]), np.array([196, 206, 218.0]), HEIGHT)[:, None, :]


def colour_of(phrase, default):
    """The colour of the first colour word in a phrase, else the default. Returns (rgb, word or None)."""
    for word in phrase.lower().replace("-", " ").split():
        if word in COLOURS:
            return COLOURS[word], word
    return default, None


def dress(model, task):
    """Colours and light on a compiled model. Returns the colours used: (object rgb, target rgb)."""
    obj, obj_word = colour_of(task["contract"]["object"], DEFAULT_OBJECT)
    target, target_word = colour_of(task["contract"]["target"], DEFAULT_TARGET)
    if np.allclose(obj, target):          # same word for both: keep them apart by shade
        target = tuple(0.62 * v for v in target)
    for g in range(model.ngeom):
        body = model.geom_bodyid[g]
        if body == model.body(OBJECT_BODY).id:
            model.geom_rgba[g, :3] = obj
        elif body == model.body(TARGET_BODY).id:
            model.geom_rgba[g, :3] = target
    model.geom_rgba[model.geom(TABLE_GEOM).id, :3] = TABLE
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:], model.vis.headlight.specular[:] = 0.52, 0.62, 0.18
    model.vis.global_.offwidth, model.vis.global_.offheight = max(WIDTH, model.vis.global_.offwidth), max(HEIGHT, model.vis.global_.offheight)
    return obj, target


def shape_of(name):
    return "ellipsoid" if name in ROUND else "cylinder" if name in CYLINDER else "capsule" if name in CAPSULE else "box"


def reshape(geom, shape):
    """Draw a scene geom that is a box as a rounder shape inside the same box. Render only."""
    half = np.array(geom.size, float)
    if shape == "ellipsoid":
        geom.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
        return
    others = sorted(range(3), key=lambda k: half[k])
    # the axis is the long side, or the short side for a flat ring such as a roll of tape
    axis = others[0] if half[others[1]] > 2.5 * half[others[0]] and half[others[2]] < 1.3 * half[others[1]] else others[2]
    a, b = [(axis + 1) % 3, (axis + 2) % 3]
    radius = min(half[a], half[b])
    mat = np.array(geom.mat, float).reshape(3, 3)
    geom.mat[:] = mat[:, [a, b, axis]]
    if shape == "capsule" and half[axis] > radius:
        geom.type, geom.size[:] = mujoco.mjtGeom.mjGEOM_CAPSULE, (radius, radius, half[axis] - radius)
    else:
        geom.type, geom.size[:] = mujoco.mjtGeom.mjGEOM_CYLINDER, (radius, radius, half[axis])


def camera(spec):
    """A close camera on the working area: it looks at a point between the arm's base, the object and the target."""
    (ox, oy), (tx, ty) = spec.object.xy_m, spec.target.xy_m
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.25 * 0.2 + 0.75 * (ox + tx) / 2, 0.75 * (oy + ty) / 2, 0.16)
    cam.distance, cam.azimuth, cam.elevation = 0.86, 148.0, -30.0
    return cam


def caption(text, tag="", tag_rgb=(40, 40, 40), legend=()):
    """An RGBA overlay the size of a frame: the sentence on a band at the bottom, a tag at the top left, and a legend
    of (rgb, words) pairs at the top right."""
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw, font = ImageDraw.Draw(layer), ImageFont.truetype(FONT, 20)
    words, lines = text.split(), [""]
    for word in words:
        trial = (lines[-1] + " " + word).strip()
        if draw.textlength(trial, font=font) > WIDTH - 28 and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = trial
    band = 14 + 26 * len(lines)
    draw.rectangle([0, HEIGHT - band, WIDTH, HEIGHT], fill=(18, 20, 24, 205))
    for k, line in enumerate(lines):
        draw.text((14, HEIGHT - band + 7 + 26 * k), line, font=font, fill=(255, 255, 255, 255))
    if tag:
        small = ImageFont.truetype(FONT, 17)
        width = draw.textlength(tag, font=small)
        draw.rounded_rectangle([10, 10, 26 + width, 40], 8, fill=(*tag_rgb, 225))
        draw.text((18, 15), tag, font=small, fill=(255, 255, 255, 255))
    small, y = ImageFont.truetype(FONT, 16), 10
    for rgb, words in legend:
        width = draw.textlength(words, font=small)
        draw.rounded_rectangle([WIDTH - width - 46, y, WIDTH - 10, y + 28], 8, fill=(255, 255, 255, 215))
        draw.rectangle([WIDTH - width - 38, y + 7, WIDTH - width - 24, y + 21], fill=(*[int(255 * v) for v in rgb], 255), outline=(60, 60, 60, 255))
        draw.text((WIDTH - width - 18, y + 5), words, font=small, fill=(20, 20, 20, 255))
        y += 34
    rgba = np.asarray(layer).astype(np.float32)
    return rgba[..., :3], rgba[..., 3:] / 255.0


def finish(frame, overlay):
    """A rendered frame with the empty background painted as sky and the caption put on."""
    frame = frame.astype(np.float32)
    empty = (frame.sum(2, keepdims=True) == 0)
    frame = np.where(empty, SKY, frame)
    rgb, alpha = overlay
    return (frame * (1 - alpha) + rgb * alpha).astype(np.uint8)


class Scene:
    """One compiled scene, dressed, with its renderer."""

    def __init__(self, spec, task, menagerie, tag="", tag_rgb=(40, 40, 40), mesh=None, row=None):
        """`mesh` is off by default. "looks": a real shape is drawn where the table has one (scenespec/analysis/meshes.py)
        and the box stays the collision shape; "library": the same, with a shape from the shape library tried first; "physical": the shape's convex hull collides, for demo clips only. A mesh
        keeps its texture unless the sentence names a colour it does not show; then it is tinted with the named colour."""
        self.spec, self.task = spec, task
        named, word = colour_of(task["contract"]["object"], None)
        library = None
        if mesh in ("library", "pinned"):          # a shape from the library (scenespec/library/shapes.py), else the mesh table, else the box; "pinned": only `row` in its resting pose, else the plain box (video v11 rule); looks only
            from scenespec.library import shapes      # noqa: PLC0415 - only these modes need the library

            self.model, self.shape_source, library = shapes.build(spec, task, menagerie, named if word else None, pinned=mesh == "pinned", row=row)
            self.has_mesh = self.shape_source != "box"
        else:
            self.model, self.has_mesh = meshes.build(spec, task, menagerie, mesh, named if word else None) if mesh else (build_scene(spec, menagerie), False)
            self.shape_source = "mesh table" if self.has_mesh else "box"
        obj, target = dress(self.model, task)
        if library:          # the library shape keeps its own colours
            for name, rgb in library["geoms"]:
                self.model.geom_rgba[self.model.geom(name).id, :3] = rgb
            obj, self.library_row = library["geoms"][0][1], library["row"]
        elif self.has_mesh and self.model.geom_matid[self.model.geom(meshes.MESH_GEOM).id] >= 0:          # a textured mesh keeps its own colours; an untextured one takes the named colour
            self.model.geom_rgba[self.model.geom(meshes.MESH_GEOM).id, :3] = 1.0
            obj = meshes.mesh_colour(task["object_name"])          # the legend shows what the mesh shows
        self.shape, self.geom = "box" if self.has_mesh or mesh == "pinned" else shape_of(task["object_name"]), self.model.geom("obj_geom").id          # a scene without a mesh keeps the rounder drawn shape, except under the pinned rule (a plain box)
        legend = ((obj, task["contract"]["object"]), (target, task["contract"]["target"]))
        self.renderer, self.cam, self.overlay = mujoco.Renderer(self.model, HEIGHT, WIDTH), camera(spec), caption(task["text"], tag, tag_rgb, legend)

    def shot(self, data):
        self.renderer.update_scene(data, self.cam)
        if self.shape != "box":
            scene = self.renderer.scene
            for k in range(scene.ngeom):
                if scene.geoms[k].objtype == mujoco.mjtObj.mjOBJ_GEOM and scene.geoms[k].objid == self.geom:
                    reshape(scene.geoms[k], self.shape)
        return finish(self.renderer.render(), self.overlay)

    def still(self):
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)
        return self.shot(data)

    def attempt(self):
        """The scripted arm trying the task: (stage 4 checks, one frame per control step)."""
        frames = []
        checks, _ = run_controller(self.model, self.spec, self.task["contract"]["relation"], on_frame=lambda m, d: frames.append(self.shot(d)))
        return checks, frames

    def close(self):
        self.renderer.close()
