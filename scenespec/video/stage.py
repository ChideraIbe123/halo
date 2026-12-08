"""Scene building and frame rendering for the video. Looks only: the scene is the one the trusted compiler builds;
only what the renderer reads is added (a table material, a floor, a sky, lights, real shapes where one is on file,
with the box kept as the collision shape). Needs mujoco and a GL backend.
"""
import math
import os
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scenespec.analysis import look, meshes
from scenespec.compile import OBJECT_BODY, TABLE_GEOM, TABLE_TOP_M, TARGET_BODY, build_scene_spec
from scenespec.multi import sim as multi_sim

W, H, FPS = 1920, 1080, 30
REC_DT = 0.008          # seconds of simulation between two recorded states (every 4th physics step)
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc")
BOLD = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc")
TASK_COLOURS = ((0.16, 0.40, 0.88), (0.85, 0.16, 0.14))
CLUTTER_COLOURS = ((0.55, 0.57, 0.60), (0.70, 0.66, 0.56), (0.45, 0.52, 0.50))
LIBRARY = None          # set by the caller to a function (name, box size in metres) -> shape dict or None, when the object library is ready


def font(size, bold=False):
    for path in (BOLD if bold else FONTS):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wood(path, size=1024, seed=7):
    """A procedural plank table surface, made here (no third-party image)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    planks = 6
    index = np.floor(y * planks).astype(int)
    tone = 0.80 + 0.05 * rng.uniform(-1, 1, planks)[index % planks]
    streak = rng.normal(0, 1, (size // 4, size)).repeat(4, 0)          # long streaks along the plank
    streak = np.cumsum(streak, 1)
    streak = (streak - streak.mean(1, keepdims=True)) / (streak.std() + 1e-9)
    fine = rng.normal(0, 1, (size, size // 64)).repeat(64, 1)
    seam = np.abs((y * planks) % 1 - 0.5) > 0.492
    tone = tone + 0.012 * streak + 0.008 * fine - 0.10 * seam
    rgb = np.stack([tone * 0.90, tone * 0.76, tone * 0.58], -1)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(path)
    return path


def shape_for(name, box_size):
    """(vertices, faces, uv or None, texture file or None, rgb or None, source) for an object name, or None: the
    object library first, then the meshes already in the repo."""
    if LIBRARY is not None:
        found = LIBRARY(name, box_size)
        if found and "vertices" in found:
            return found["vertices"], found["faces"], found.get("uv"), found.get("texture"), found.get("rgb"), found.get("source", "library")
    if os.environ.get("VIDEO_NATURAL"):          # library shapes in their resting pose only; otherwise the plain box
        return None
    found = meshes.fitted(name, box_size)
    if found:
        vertices, faces, uv, image = found
        return vertices, faces, uv, str(image), None, "repo mesh table"
    return None


def attach(scene, body, box, name, key, phrase=None):
    """Draw a real shape on a body in place of its box (looks only). Returns the shape's source or None. The library is
    asked with the phrase as the sentence gives it, as the demo does: a bare head noun matched other things."""
    if LIBRARY is not None:          # a library shape comes as one part per colour group
        found = LIBRARY(phrase or name, 2 * np.asarray(box.size, float))
        if found and found.get("parts"):
            for k, (vertices, faces, rgb) in enumerate(found["parts"]):
                asset = scene.add_mesh(name=f"{key}_shape{k}")
                asset.uservert, asset.userface = np.asarray(vertices, np.float32).ravel().tolist(), np.asarray(faces, np.int32).ravel().tolist()
                asset.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                geom = scene.body(body).add_geom(name=f"{key}_shape{k}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{key}_shape{k}", pos=list(box.pos), quat=list(box.quat), rgba=[*rgb, 1.0])
                geom.mass, geom.contype, geom.conaffinity = 0.0, 0, 0
            box.rgba = [*list(box.rgba)[:3], 0.0]
            return found.get("source", "library")
    found = shape_for(name, 2 * np.asarray(box.size, float))
    if found is None:
        return None
    vertices, faces, uv, image, rgb, source = found
    asset = scene.add_mesh(name=f"{key}_shape")
    asset.uservert, asset.userface = np.asarray(vertices, np.float32).ravel().tolist(), np.asarray(faces, np.int32).ravel().tolist()
    extra = {}
    if uv is not None and image and Path(image).exists():
        asset.usertexcoord = np.column_stack([np.asarray(uv)[:, 0], 1.0 - np.asarray(uv)[:, 1]]).astype(np.float32).ravel().tolist()
        scene.add_texture(name=f"{key}_shape_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(image))
        material = scene.add_material(name=f"{key}_shape_mat")
        textures = list(material.textures)
        textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{key}_shape_tex"
        material.textures = textures
        extra = dict(material=f"{key}_shape_mat")
    asset.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    geom = scene.body(body).add_geom(name=f"{key}_shape_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{key}_shape", pos=list(box.pos), quat=list(box.quat),
                                     rgba=[*(rgb if rgb is not None else (1, 1, 1)), 1] if extra or rgb is not None else list(box.rgba), **extra)
    geom.mass, geom.contype, geom.conaffinity = 0.0, 0, 0
    box.rgba = [*list(box.rgba)[:3], 0.0]
    return source


def dress(scene, folder):
    """Table material, floor, sky, lights and render quality on an MjSpec, before it is compiled."""
    scene.add_texture(name="v_wood", type=mujoco.mjtTexture.mjTEXTURE_2D, file=wood(str(Path(folder) / "wood.png")))
    table = scene.add_material(name="v_table")
    textures = list(table.textures)
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "v_wood"
    table.textures = textures
    table.texrepeat, table.reflectance, table.specular, table.shininess = [1.0, 1.0], 0.06, 0.2, 0.3
    slab = next(g for g in scene.worldbody.geoms if g.name == TABLE_GEOM)
    slab.material, slab.rgba = "v_table", [1, 1, 1, 1]
    scene.add_texture(name="v_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.93, 0.95, 0.98], rgb2=[0.70, 0.76, 0.85], width=256, height=1536)
    floor = scene.add_material(name="v_floor")
    floor.rgba, floor.reflectance, floor.specular = [0.80, 0.82, 0.86, 1], 0.04, 0.1
    scene.worldbody.add_geom(name="v_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], pos=[0.5, 0, -0.0205], material="v_floor", contype=0, conaffinity=0)
    scene.worldbody.add_light(name="v_key", pos=[-0.3, -1.4, 2.0], dir=[0.45, 0.75, -1.0], diffuse=[0.62, 0.60, 0.56], specular=[0.25, 0.25, 0.25], castshadow=True, cutoff=70, exponent=2)
    scene.worldbody.add_light(name="v_fill", pos=[1.8, 1.2, 1.6], dir=[-0.8, -0.6, -0.8], diffuse=[0.22, 0.24, 0.28], specular=[0, 0, 0], castshadow=False, cutoff=80)
    scene.visual.quality.offsamples, scene.visual.quality.shadowsize = 4, 4096
    scene.visual.global_.offwidth, scene.visual.global_.offheight = W, H
    scene.visual.headlight.ambient, scene.visual.headlight.diffuse, scene.visual.headlight.specular = [0.38, 0.38, 0.40], [0.22, 0.22, 0.22], [0, 0, 0]


def finish_lights(model):
    for k in range(model.nlight):          # the scene's own top light stays, softer, and casts no second shadow
        if model.light(k).name not in ("v_key", "v_fill"):
            model.light_diffuse[k], model.light_castshadow[k] = 0.18, 0


class Scene:
    """One scene for the video: the compiled model, which geoms belong to the table, the target and each object,
    and which real shapes were drawn."""

    def __init__(self, spec, task, menagerie, multi=False, ghosts=()):
        """`ghosts`: faint boxes [(size in metres, xy, alpha[, height of the base above the table])] drawn on the table, looks only (no collisions): the
        real size range of an object, for comparison."""
        self.spec, self.task, self.multi, self.shapes = spec, task, multi, {}
        folder = tempfile.mkdtemp(prefix="video_")
        if multi:
            bodies, scene = multi_sim.body_names(spec), multi_sim.build_scene_spec(spec, Path(menagerie))
            clutter = iter(CLUTTER_COLOURS)
            for o in spec.objects:
                body = bodies[o.name]
                box = next(g for g in scene.body(body).geoms if g.name == f"{body}_geom")
                box.rgba = [*(TASK_COLOURS[spec.task_objects.index(o.name)] if o.name in spec.task_objects else next(clutter)), 1]
                source = attach(scene, body, box, o.name, body)
                if source:
                    self.shapes[o.name] = source
            self.object_bodies = list(bodies.values())
        else:
            scene = build_scene_spec(spec, Path(menagerie))
            box = next(g for g in scene.body(OBJECT_BODY).geoms if g.name == "obj_geom")
            rgb, _ = look.colour_of(task["contract"]["object"], look.DEFAULT_OBJECT)
            box.rgba = [*rgb, 1]
            source = attach(scene, OBJECT_BODY, box, task["object_name"], "obj", phrase=task["contract"]["object"])
            if source:
                self.shapes[task["object_name"]] = source
            self.object_bodies = [OBJECT_BODY]
        target_rgb, _ = look.colour_of(task["contract"]["target"], look.DEFAULT_TARGET)
        for g in scene.body(TARGET_BODY).geoms:
            g.rgba = [*target_rgb, 1]
        for k, (size, xy, alpha, *above) in enumerate(ghosts):          # an optional fourth value: the height of its base above the table
            scene.worldbody.add_geom(name=f"ghost{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[v / 2 for v in size], pos=[xy[0], xy[1], TABLE_TOP_M + (above[0] if above else 0.0) + size[2] / 2 + 0.001],
                                     rgba=[1.0, 1.0, 1.0, alpha], contype=0, conaffinity=0)
        dress(scene, folder)
        self.model = scene.compile()
        finish_lights(self.model)
        m = self.model
        self.groups = dict(target=[g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(TARGET_BODY).id],
                           objects=[g for g in range(m.ngeom) if m.geom_bodyid[g] in {m.body(b).id for b in self.object_bodies}])
        points = np.array(([o.xy_m for o in spec.objects] if multi else [spec.object.xy_m]) + [spec.target.xy_m])
        self.centre = (0.25 * 0.25 + 0.75 * points[:, 0].mean(), 0.75 * points[:, 1].mean(), 0.12)

    def attempt(self):
        """(states, checks): the scripted arm trying the task; `states` are joint positions every REC_DT seconds."""
        relation = self.task["contract"]["relation"]
        if self.multi:
            return record(lambda: multi_sim.run_controller(self.model, self.spec, relation)[0])
        from scenespec.controller import run_controller      # noqa: PLC0415

        return record(lambda: run_controller(self.model, self.spec, relation)[0])

    def settle(self, seconds=3.0):
        """States of the scene left alone with the arm at its start pose, for a scene the arm cannot try."""
        from scenespec.simcheck import HOME_Q      # noqa: PLC0415

        data = mujoco.MjData(self.model)
        data.qpos[:7] = HOME_Q
        data.ctrl[:7] = HOME_Q
        mujoco.mj_forward(self.model, data)
        states = [data.qpos.copy()]
        for k in range(int(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, data)
            if k % 4 == 3:
                states.append(data.qpos.copy())
        return states


def record(run):
    """(states, result of run()): every 4th physics step of the longest simulation `run` does is kept."""
    kept, step = {}, mujoco.mj_step

    def stepping(model, data, *more):
        step(model, data, *more)
        entry = kept.setdefault(id(data), [0, []])
        entry[0] += 1
        if entry[0] % 4 == 0:
            entry[1].append(data.qpos.copy())

    mujoco.mj_step = stepping
    try:
        result = run()
    finally:
        mujoco.mj_step = step
    states = max((e[1] for e in kept.values()), key=len, default=[])
    return states, result


class Player:
    """Renders frames of one scene at a size, with groups of geoms hidden or dropping in."""

    def __init__(self, scene, width=W, height=H):
        self.scene, self.model, self.data = scene, scene.model, mujoco.MjData(scene.model)
        self.renderer = mujoco.Renderer(scene.model, height, width)
        self.cam = mujoco.MjvCamera()

    def frame(self, qpos, azimuth=148.0, elevation=-26.0, distance=1.05, lift=None, lookat=None):
        """`lift`: {group name: metres above its place}; a group lifted by 50 or more is out of sight."""
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        if callable(lookat):          # a point that follows the simulation, for example the held object
            lookat = lookat(self.data)
        self.cam.lookat[:] = lookat if lookat is not None else self.scene.centre
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.renderer.update_scene(self.data, self.cam)
        if lift:
            up = {g: dz for name, dz in lift.items() if dz for g in self.scene.groups[name]}
            view = self.renderer.scene
            for k in range(view.ngeom):
                if view.geoms[k].objtype == mujoco.mjtObj.mjOBJ_GEOM and view.geoms[k].objid in up:
                    view.geoms[k].pos[2] += up[view.geoms[k].objid]
        return self.renderer.render()

    def close(self):
        self.renderer.close()


def ease(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def drop(t, start, seconds=0.5, height=0.35):
    """Metres above its place at time t for something that drops in at `start`."""
    return 50.0 if t < start else height * (1 - ease((t - start) / seconds))


def wrap(draw, text, face, width):
    lines = [""]
    for word in text.split():
        trial = (lines[-1] + " " + word).strip()
        if draw.textlength(trial, font=face) > width and lines[-1]:
            lines.append(word)
        else:
            lines[-1] = trial
    return lines


def caption(frame, sentence="", typed=1.0, tags=(), scale=1.0):
    """The frame with the task sentence on a band at the bottom (the first `typed` share of it, as if typed) and
    tags [(text, (r, g, b), "left" | "right" | x in pixels, row)] at the top."""
    image = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width, height = image.size
    if sentence:
        face = font(round(46 * scale))
        lines = wrap(draw, sentence, face, width - round(160 * scale))
        shown, left = round(len(sentence) * typed), 0
        band = round((40 + 62 * len(lines)) * scale)
        draw.rectangle([0, height - band, width, height], fill=(16, 18, 22, 200))
        for k, line in enumerate(lines):
            part = line[: max(0, shown - left)]
            left += len(line) + 1
            draw.text((round(80 * scale), height - band + round((20 + 62 * k) * scale)), part + ("|" if typed < 1 and 0 < len(part) < len(line) else ""), font=face, fill=(255, 255, 255, 255))
    face = font(round(32 * scale), bold=True)
    for text, rgb, side, row in tags:
        w = draw.textlength(text, font=face)
        x = round(40 * scale) if side == "left" else width - w - round(72 * scale) if side == "right" else side
        y = round((36 + 70 * row) * scale)
        draw.rounded_rectangle([x, y, x + w + round(32 * scale), y + round(54 * scale)], round(12 * scale), fill=(*rgb, 225))
        draw.text((x + round(16 * scale), y + round(8 * scale)), text, font=face, fill=(255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))
