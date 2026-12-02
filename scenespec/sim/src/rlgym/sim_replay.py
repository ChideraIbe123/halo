"""Step 4b: assemble a MuJoCo scene for a DROID step, replay the teleop commands, and score it with the same
reward harness as the real demo.

Scene (robot base frame = MuJoCo world; Menagerie Panda at the origin, verified < 0.1 mm against DROID FK):
  table        static box whose top is at the support height implied by the grasp (TCP height at the first
               grasp frame minus the object's half height)
  object       free body at the robot's grasp point (the robot's own data pins it to mm -- better than vision);
               primitive shape / size from the object noun (block, marker, toy, plate, bottle, ...)
  destination  at its triangulated xy (rlgym.triangulate --instances, ~6 cm): a hollow container (floor + 4 walls)
               for `inside`, a flat support for `on_top`; resting on the table
Replay: arm actuators track the recorded joint positions (interpolated to the 2 ms physics step), gripper ctrl =
255 * (1 - commanded closure). Sim state per DROID frame -> rlgym.harness (grasped = contact with both fingers).

  .venv/bin/python -m rlgym.sim_replay --droid ~/rl-gym-data/droid --tasks data/tasks/droid \
      --triangulated ~/rl-gym-data/triangulated_inst.json --menagerie third_party/mujoco_menagerie --episodes 9 10
"""
import math
import argparse
import json
from pathlib import Path

import numpy as np

from .harness import StepHarness
from .source_droid import tcp_positions

SHAPES = {  # noun -> (type, size args, half height) ; sizes in metres
    "block": ("box", "0.025 0.025 0.025", 0.025), "cube": ("box", "0.025 0.025 0.025", 0.025),
    "marker": ("capsule", "0.009 0.055", 0.009), "pen": ("capsule", "0.006 0.06", 0.006),
    "toy": ("box", "0.035 0.035 0.035", 0.035), "plate": ("cylinder", "0.09 0.008", 0.008),
    "bottle": ("cylinder", "0.03 0.09", 0.09), "container": ("cylinder", "0.03 0.08", 0.08),
    "cup": ("cylinder", "0.035 0.045", 0.045), "can": ("cylinder", "0.033 0.06", 0.06),
}
CONTAINERS = {"bowl", "box", "pot", "bin", "basket", "bag", "cup", "mug", "jar", "container"}
MASS_KG = {"bottle": 0.25, "container": 0.15, "plate": 0.2, "toy": 0.05, "plush": 0.04, "marker": 0.015, "pen": 0.01,
           "block": 0.03, "cup": 0.1, "can": 0.3}


# Robotiq mount on the Panda flange (rotation about the approach axis). Was the Franka-hand -45 deg, which left the
# simulated fingers closing 45 deg off DROID's: the real wrist camera's horizontal axis -- along which the fingers
# appear -- matches the DROID end-effector y axis (median |dot| 0.946 over 352 frames); -90 deg puts the simulated pad axis on EE y (|dot| 1.000).
import os as _os
GRIPPER_MOUNT_QUAT = [float(x) for x in _os.environ.get("RLGYM_GRIPPER_QUAT", "0.7071068 0 0 -0.7071068").split()]


# Box stand-in half-width floor. Was 6 mm (12 mm wide), which made 4-7 mm objects (spoons, forks) 2-3x too wide
# (grip error up to 47 mm); now matches the grasp rule's thinnest accepted object (~1.7 mm of finger travel).
MIN_HALF_W = float(_os.environ.get("RLGYM_MIN_HALF_W", "0.001"))


def mass_for(noun):
    return next((m for k, m in MASS_KG.items() if k in (noun or "")), 0.08)


def shape_for(noun):
    for key, value in SHAPES.items():
        if key in (noun or ""):
            return value
    return ("box", "0.03 0.03 0.03", 0.03)


LONG_HALF = {"marker": 0.06, "pen": 0.065, "bottle": 0.035, "plate": 0.09}


def long_half_for(noun, half_w, length=None):
    """Half extent of the object's box along the horizontal axis PERPENDICULAR to the finger closing axis. The
    gripper measures the extent across the fingers only; this one is never observed. `length` (a scene key set by a
    geometry hypothesis, metres, full extent) overrides the default, which is the category value or the width."""
    if length:
        return float(length) / 2
    return LONG_HALF.get((noun or "").split()[-1] if noun else "", half_w)


def container_xml(name, c, half=0.07, height=0.06, wall=0.006):
    x, y, z = c
    parts = [f'<geom type="box" size="{half} {half} {wall}" pos="0 0 {wall}" rgba="0.3 0.6 0.3 1"/>']
    for dx, dy, sx, sy in ((half, 0, wall, half), (-half, 0, wall, half), (0, half, half, wall), (0, -half, half, wall)):
        parts.append(f'<geom type="box" size="{sx} {sy} {height / 2}" pos="{dx} {dy} {height / 2}" rgba="0.3 0.6 0.3 1"/>')
    return f'<body name="{name}" pos="{x} {y} {z}">{"".join(parts)}</body>'


def scene_xml(table_top, obj_name, obj_pos, obj_noun, dest_name, dest_xy, relation, dest_noun, width=None, yaw=0.0):
    kind, size, half_h = shape_for(obj_noun)
    euler = ' euler="0 1.5708 0"' if kind == "capsule" else ""
    if width is not None:
        # measured from the gripper closure at the grasp: the object's extent across the fingers; oriented so that
        # extent lies along the fingers' closing axis (hand y at the grasp)
        half_w = max(MIN_HALF_W, min(0.04, width / 2))
        long_half = {"marker": 0.06, "pen": 0.065, "bottle": 0.035, "plate": 0.09}.get((obj_noun or "").split()[-1], half_w)
        kind, size, euler = "box", f"{long_half} {half_w} {half_h}", f' euler="0 0 {yaw}"'
    dest = ""
    if dest_name and dest_xy is not None:
        if relation == "inside" or (dest_noun in CONTAINERS and relation != "on_top"):
            dest = container_xml("dest", (dest_xy[0], dest_xy[1], table_top))
        else:
            h = 0.008 if dest_noun == "plate" else 0.03
            dest = (f'<body name="dest" pos="{dest_xy[0]} {dest_xy[1]} {table_top + h}">'
                    f'<geom type="box" size="0.08 0.08 {h}" rgba="0.8 0.5 0.2 1"/></body>')
    return f"""<mujoco model="rlgym replay">
  <include file="panda.xml"/>
  <option timestep="0.002" cone="elliptic" impratio="10"/>
  <worldbody>
    <light pos="0 0 2"/>
    <geom name="table" type="box" size="0.6 0.8 0.02" pos="0.5 0 {table_top - 0.02}" rgba="0.7 0.7 0.7 1"/>
    <body name="obj" pos="{obj_pos[0]} {obj_pos[1]} {table_top + half_h + 0.002}">
      <freejoint/>
      <geom name="obj_geom" type="{kind}" size="{size}"{euler} mass="0.08" friction="1.2 0.02 0.001" rgba="0.2 0.3 0.9 1"/>
    </body>
    {dest}
  </worldbody>
</mujoco>"""


def build_model(menagerie, table_top, obj_pos, obj_noun, dest_xy, relation, dest_noun, width=None, yaw=0.0, mesh_file=None, mesh_half_h=None, noslip=5, half_h=None, mesh_parts=None, return_spec=False, robot=None, mass_scale=1.0, friction_scale=1.0, dest_params=None, apply_physics_fit=True, length=None, base=None, extra_objects=None, asset_dir=None, table=None, inertial=None, dest_mesh=None, look=None):
    """Panda arm (no hand) + Robotiq 2F-85 at the Menagerie hand frame (DROID's hardware), plus table / object /
    destination. Returns (model, names). `mass_scale` / `friction_scale` multiply the object's category mass and
    sliding friction (rlgym.posterior samples them from the pack's continuous posterior; 1.0 = the category value).
    `apply_physics_fit`: apply the profile's `physics_fit` (rlgym.calibrate) -- the calibration adapter passes False
    because it fits those parameters relative to this un-fitted model. `look`: colours measured from the recording
    (rlgym.relief): object_rgb / dest_rgb / table_rgb (0-255) and `texture` (file, centre, half: the table's own
    picture laid on it). Appearance only; without it the scene keeps its fixed colours."""
    import mujoco
    look = look or {}
    tone = lambda rgb, default: default if rgb is None else [float(v) / 255.0 for v in rgb] + [1.0]     # noqa: E731
    local = lambda f: Path(asset_dir) / f if asset_dir is not None and not Path(f).is_absolute() else Path(f)   # noqa: E731

    def wear(body, name, spec):
        """A thing's measured look (rlgym.relief.skin): a textured surface that touches nothing. Returns the group
        for the body's colliding pieces: hidden when it has a skin."""
        if not spec:
            return 0
        arm.add_texture(name=f"{name}_picture", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(local(spec["texture"])))
        m = arm.add_material(name=f"{name}_picture")
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_picture"
        arm.add_mesh(name=f"{name}_skin", file=str(local(spec["mesh"])))
        body.add_geom(name=f"{name}_skin", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_skin", material=f"{name}_picture", contype=0, conaffinity=0, mass=0)
        return 3
    obj_mass = mass_for(obj_noun) * float(mass_scale)
    obj_friction = [1.5 * float(friction_scale), 0.02, 0.001]
    from .robots import load
    prof = load(robot) if robot else load()
    arm = mujoco.MjSpec.from_file(str(menagerie / prof["arm_mjcf"]))
    grip = mujoco.MjSpec.from_file(str(menagerie / prof["gripper_mjcf"]))
    flange = arm.body(prof["flange_body"]).add_site(name="flange", pos=prof["mount_pos"], quat=prof["mount_quat"])
    fitted = physics_fit_values(prof) if apply_physics_fit else {}  # rlgym.calibrate: identified parameters only
    pad_scale = fitted.get("gripper.pad_friction", 1.0)
    for geom in grip.geoms:  # Robotiq silicone pads: high friction (rubber on household objects)
        if "pad" in (geom.name or "") or "pad" in str(getattr(geom, "classname", "")):
            geom.friction = [prof["pad_friction"][0] * pad_scale] + list(prof["pad_friction"][1:])
    flange.attach_body(grip.worldbody.first_body(), prof["gripper_prefix"], "")
    arm.option.timestep = 0.002
    arm.memory = 512 * 2 ** 20   # contact arena: the default 16 MB overflowed with a dozen camera things in one scene
    arm.option.noslip_iterations = noslip  # stops objects creeping out of a closed grip
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm.option.impratio = 10
    wb = arm.worldbody
    wb.add_light(pos=[0, 0, 2])
    # the support surface: a 1.2 x 1.6 m slab starting `near` metres from the robot's base axis, facing direction `yaw`.
    # The default starts 10 cm behind the base; rlgym.pipeline.fit_table moves it when the recorded arm would be inside
    t_yaw, t_near = (float(table["yaw"]), float(table["near"])) if table else (0.0, -0.1)
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.6, 0.8, 0.02], euler=[0, 0, t_yaw],
                pos=[(t_near + 0.6) * math.cos(t_yaw), (t_near + 0.6) * math.sin(t_yaw), table_top - 0.02], rgba=tone(look.get("table_rgb"), [0.5, 0.5, 0.5, 1]))
    if look.get("texture"):
        # the measured picture of the table, on a sheet that touches nothing, just above the slab
        tex = look["texture"]
        file = Path(asset_dir) / tex["file"] if asset_dir is not None and not Path(tex["file"]).is_absolute() else Path(tex["file"])
        arm.add_texture(name="table_picture", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(file))
        mat = arm.add_material(name="table_picture")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table_picture"
        wb.add_geom(name="table_picture", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[float(tex["half"]), float(tex["half"]), 0.01], pos=[tex["centre"][0], tex["centre"][1], table_top + 0.0005],
                    material="table_picture", contype=0, conaffinity=0)
    kind, size, prior_half_h = shape_for(obj_noun)
    half_h = prior_half_h if half_h is None else half_h
    half_w = max(MIN_HALF_W, min(0.04, (width or 0.05) / 2))
    long_half = long_half_for(obj_noun, half_w, length)
    if mesh_file is not None:
        # SAM 3D shape, already scaled / oriented / centred (mesh frame origin = grasp xy, bottom at z = 0)
        body = wb.add_body(name="obj", pos=[obj_pos[0], obj_pos[1], table_top + 0.002])
        body.add_freejoint()
        files = list(mesh_parts) if mesh_parts else [mesh_file]
        hide = wear(body, "obj", look.get("object_skin"))
        if inertial:
            # mass, centre of mass and inertia of the whole shape, computed once from the union of its parts
            # (rlgym.asset_library.union_inertia). Left to the simulator, each part would add its own mass and inertia
            # and every overlap between parts would count twice.
            m = (float(inertial["mass"]) if inertial.get("mass") else mass_for(obj_noun)) * float(mass_scale)
            body.explicitinertial = True
            body.mass, body.ipos, body.fullinertia = m, [float(x) for x in inertial["com"]], [m * float(x) for x in inertial["inertia_per_mass"]]
        for k, f in enumerate(files):  # convex parts (or the single hull); without an inertial, the mass is split equally
            arm.add_mesh(name=f"obj_mesh{k}", file=str(f))
            body.add_geom(name="obj_geom" if k == 0 else f"obj_geom{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"obj_mesh{k}",
                          mass=obj_mass / len(files), friction=obj_friction, rgba=tone(look.get("object_rgb"), [0.2, 0.3, 0.9, 1]), group=hide)
    else:
        body = wb.add_body(name="obj", pos=[obj_pos[0], obj_pos[1], table_top + half_h + 0.002], euler=[0, 0, yaw])
        body.add_freejoint()
        foot = base and base.get("half") and base.get("height")
        body.add_geom(name="obj_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[long_half, half_w, half_h], mass=obj_mass * (0.5 if foot else 1.0),
                      friction=obj_friction, rgba=tone(look.get("object_rgb"), [0.2, 0.3, 0.9, 1]))
        if foot:
            # the part held between the fingers belongs to a body that stood on its own (rlgym.hypotheses.stable_base):
            # a wide, low foot under it, below the fingertips' reach, carrying the other half of the mass
            body.add_geom(name="obj_base", type=mujoco.mjtGeom.mjGEOM_BOX, size=[float(base["half"]), float(base["half"]), float(base["height"]) / 2],
                          pos=[0, 0, -half_h + float(base["height"]) / 2], mass=obj_mass * 0.5, friction=obj_friction, rgba=[0.2, 0.3, 0.9, 0.6])
    # a camera whose pose rlgym.render sets per frame from the recording's calibrated cameras
    wb.add_camera(name="view", pos=[1.2, 0.0, 0.6], fovy=58)
    # the other things on the table, as the camera saw them (rlgym.scene_from_video): free boxes the hand can bump
    for k, e in enumerate(extra_objects or []):
        lx, ly, lz = (float(v) for v in e["size"])
        parts = [Path(asset_dir) / f if asset_dir is not None and not Path(f).is_absolute() else Path(f) for f in (e.get("mesh_parts") or [])]
        if parts:
            # a frozen real shape (rlgym.shapes): convex parts in the thing's own frame (footprint centre on the
            # table, z up, already in world orientation), so the body sits at the measured place unrotated
            b = wb.add_body(name=f"extra{k}", pos=[e["xy"][0], e["xy"][1], table_top + 0.002])
        else:
            b = wb.add_body(name=f"extra{k}", pos=[e["xy"][0], e["xy"][1], table_top + lz / 2 + 0.002], euler=[0, 0, float(e.get("yaw", 0.0))])
        if not e.get("static"):
            b.add_freejoint()
        if parts:
            hide = wear(b, f"extra{k}", e.get("skin"))
            for j, f in enumerate(parts):
                arm.add_mesh(name=f"extra{k}_mesh{j}", file=str(f))
                b.add_geom(name=f"extra{k}_geom" if j == 0 else f"extra{k}_geom{j}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"extra{k}_mesh{j}",
                           mass=float(e.get("mass", 0.2)) / len(parts), friction=[1.0, 0.02, 0.001], rgba=tone(e.get("rgb"), [0.55, 0.55, 0.6, 1]), group=hide)
        else:
            b.add_geom(name=f"extra{k}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[lx / 2, ly / 2, lz / 2], mass=float(e.get("mass", 0.2)),
                       friction=[1.0, 0.02, 0.001], rgba=tone(e.get("rgb"), [0.55, 0.55, 0.6, 1]))
    if dest_xy is not None:
        dest = wb.add_body(name="dest", pos=[dest_xy[0], dest_xy[1], table_top])
        if dest_mesh:
            # the destination as the camera saw it: the task's label named it, a tracker followed it, and its shape
            # was generated from the video (rlgym.shapes); convex parts in its own frame (footprint centre on the
            # table, world orientation), fixed in place like the parametric containers below
            hide = wear(dest, "dest", look.get("dest_skin"))
            for k, f in enumerate(dest_mesh):
                arm.add_mesh(name=f"dest_mesh{k}", file=str(Path(asset_dir) / f if asset_dir is not None and not Path(f).is_absolute() else f))
                dest.add_geom(name=f"dest_geom{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"dest_mesh{k}", rgba=tone(look.get("dest_rgb"), [0.75, 0.45, 0.2, 1]), group=hide)
        elif relation == "inside" or (dest_noun in CONTAINERS and relation != "on_top"):
            # container from the scene's demo-derived parameters (rlgym.container: dest_half / dest_height /
            # dest_round), legacy 14 x 14 x 6 cm box when the scene has none
            from .container import LEGACY, geoms
            for g in geoms(dest_params or LEGACY):
                kind, size, pos = g[0], g[1], g[2]
                extra = dict(euler=[0, 0, g[3]]) if len(g) > 3 else {}
                dest.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER if kind == "cylinder" else mujoco.mjtGeom.mjGEOM_BOX, size=list(size) + [0] * (3 - len(size)), pos=pos, **extra)
        else:
            h = 0.008 if dest_noun == "plate" else 0.03
            dest.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.08, 0.08, h], pos=[0, 0, h])
    scale = prof.get("actuator_gain_scale")
    if scale:  # A6: per-group kp / kv scales fitted to the dataset's commanded -> measured joints (rlgym.exp_a6_fit_gains)
        acts = list(arm.actuators)
        for gi, grp in enumerate(scale["groups"]):
            for a in grp:
                acts[a].gainprm[0] *= scale["kp"][gi]
                acts[a].biasprm[1] *= scale["kp"][gi]  # position actuator: biasprm = [0, -kp, -kv]
                acts[a].biasprm[2] *= scale["kv"][gi]
    if fitted:  # on top of any legacy A6 scale above (the fit was made relative to that model)
        acts = list(arm.actuators)
        for gi, grp in enumerate(arm_gain_groups(len(prof["arm_joints"]))):
            kp, kv = fitted.get(f"arm.kp.g{gi}", 1.0), fitted.get(f"arm.kv.g{gi}", 1.0)
            for a in grp:
                acts[a].gainprm[0] *= kp; acts[a].biasprm[1] *= kp; acts[a].biasprm[2] *= kv
    return arm if return_spec else arm.compile()  # the spec is what rlgym.export_pack serialises (one builder for both)


def arm_gain_groups(n):
    """The three actuator groups the calibration registry scales (first / middle / last third of the arm)."""
    return [list(range(0, n // 3)), list(range(n // 3, 2 * n // 3)), list(range(2 * n // 3, n))]


def physics_fit_values(prof):
    """The parameters of a profile's `physics_fit` block that the data IDENTIFIED (rlgym.calibrate.identify); blocks
    written before identification existed list no `identified` key and are not applied (their values include noise
    for parameters the data never constrained)."""
    block = prof.get("physics_fit") or {}
    return {k: float(block["values"][k]) for k in block.get("identified", []) if k in block.get("values", {})}


def gripper_travel_s(prof):
    """Seconds for full gripper travel (rlgym.gripper): the calibrated value when identified, else the profile's
    `gripper_slew_s`, else 0 (no rate limit)."""
    override = _os.environ.get("RLGYM_GRIPPER_TRAVEL_S")  # experiment switch (inherited by pipeline workers)
    if override:
        return float(override)
    return float(physics_fit_values(prof).get("gripper.full_travel_s", prof.get("gripper_slew_s", 0) or 0))


def prepare_asset(assets, ep, name, closing, width, tag, min_iou=0.5, grasp_xy=None):
    """SAM 3D asset for `name` if its source-view mask IoU >= min_iou: uniformly rescaled so its extent along the
    finger closing axis equals the gripper-measured width (clamped x0.4..x2.5), centred on the grasp xy, bottom at 0.
    Writes an STL; returns (path, info) or (None, None)."""
    import trimesh
    folder = assets / f"scene_{ep:03d}"
    if not (folder / "results.json").exists():
        return None, None
    rec = next((r for r in json.loads((folder / "results.json").read_text()) if r["name"] == name), None)
    if rec is None or rec["mask_iou"] < min_iou:
        return None, None
    mesh = trimesh.load(folder / rec["path"], force="mesh", process=True)
    v = np.asarray(mesh.vertices) - mesh.bounds.mean(0)
    axis = np.array([closing[0], closing[1], 0.0]); axis /= max(np.linalg.norm(axis), 1e-9)
    extent = float(np.ptp(v @ axis))
    scale = float(np.clip(width / max(extent, 1e-4), 0.4, 2.5))
    v = v * scale
    v[:, 2] -= v[:, 2].min()
    # Off-centre grasps: if the object's centre was triangulated from the views (rlgym.locate_pregrasp), shift the mesh
    # so its centre sits at that offset from the grasp point (the mesh frame origin is the grasp xy). Accepted only when
    # physically consistent: >= 3 views whose rays agree (residual <= 2 cm) and the grasp point stays inside the object's footprint.
    offset_used = None
    # (>= 3 baseline-separated views: two rays always nearly meet, so a 2-view residual validates nothing)
    if (grasp_xy is not None and rec.get("center_world") and (rec.get("center_views") or 0) >= 3
            and (rec.get("center_residual_m") or 1.0) <= 0.02):
        off = np.asarray(rec["center_world"][:2]) - np.asarray(grasp_xy)
        from scipy.spatial import Delaunay
        if Delaunay(v[:, :2] + off).find_simplex(np.zeros((1, 2)))[0] >= 0:
            v[:, :2] += off
            offset_used = off.round(4).tolist()
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="rlgym_obj_"))  # per call: UR5 and DROID pipelines share episode numbers
    out = tmp / f"ep{tag:03d}.stl"
    # MuJoCo collides with the convex hull of a mesh anyway; exporting the hull keeps the file small (SAM 3D
    # meshes exceed MuJoCo's 200k-face STL limit)
    scaled = trimesh.Trimesh(v, mesh.faces, process=False)
    scaled.convex_hull.export(out)
    # MuJoCo collides with each mesh's convex hull, so one hull turns a cup / pot / lid into a solid block. Approximate
    # convex decomposition (CoACD, library-default concavity threshold 0.05) keeps hollow shapes hollow.
    parts = []
    try:
        import coacd
    except ImportError:  # decomposition unavailable: single convex hull, as before
        coacd = None
    if coacd is not None:
        coacd.set_log_level("error")
        # SAM 3D meshes have up to ~1.2M faces: vertex-clustering decimation on a grid of 1/64 of the object size first
        # (bounded memory / time; far below the contact detail that matters for a grasp)
        pitch = float(scaled.extents.max()) / 64
        keys, inverse = np.unique(np.round(np.asarray(scaled.vertices) / pitch).astype(np.int64), axis=0, return_inverse=True)
        faces = inverse.reshape(-1)[np.asarray(scaled.faces)]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        light = trimesh.Trimesh(keys * pitch, np.unique(np.sort(faces, axis=1), axis=0), process=True)
        for k, (pv, pf) in enumerate(coacd.run_coacd(coacd.Mesh(np.asarray(light.vertices), np.asarray(light.faces)), max_convex_hull=16)):
            part = tmp / f"ep{tag:03d}_part{k:02d}.stl"
            trimesh.Trimesh(pv, pf, process=False).export(part)
            parts.append(part)
    return out, dict(name=name, mask_iou=rec["mask_iou"], scale=scale, half_h=float(v[:, 2].max() / 2), parts=[str(x) for x in parts],
                     centre_offset_m=offset_used)


def run_episode(droid, tasks, tri, menagerie, ep, assets=None, dest_mode="vision"):
    import mujoco
    import pyarrow.parquet as pq
    task = json.loads((tasks / f"episode_{ep:06d}.task.json").read_text())
    step = task["steps"][-1]
    d = pq.read_table(droid / "data/chunk-000/file-000.parquet", filters=[("episode_index", "=", ep)]).to_pandas().sort_values("frame_index")
    q = np.stack(d["observation.state.joint_position"].map(np.ravel).to_numpy())
    cart = np.stack(d["observation.state.cartesian_position"].map(np.ravel).to_numpy())
    cmd = np.stack(d["action.gripper_position"].map(np.ravel).to_numpy())[:, 0]
    meas = np.stack(d["observation.state.gripper_position"].map(np.ravel).to_numpy())[:, 0]
    tcp = tcp_positions(cart)
    closed = cmd > 0.5
    settled = np.zeros(len(meas), bool); settled[3:] = np.abs(meas[3:] - meas[:-3]) < 0.01
    blocked = np.flatnonzero(closed & settled & (meas < 0.95) & (meas > 0.05))
    if not len(blocked):
        return dict(episode=ep, error="no grasp in the recorded signals")
    g = blocked[0]
    obj_noun = (step["object"] or "").split()[-1]
    _, _, half_h = shape_for(step["object"])
    table_top = float(tcp[g, 2] - half_h)
    dest_noun = (step["destination"] or "").split()[-1] if step["destination"] else None
    dest_xy = None
    if dest_mode == "release" and step["destination"] and step["relation"] in ("inside", "on_top"):
        # hindsight: the gripper opened over the real destination -> release TCP xy (isolates physics fidelity)
        dest_xy = tcp[blocked[-1], :2].copy()
    else:
        t = tri.get(str(ep), {}).get(step["destination"] or "", {})
        if t.get("pos"):
            dest_xy = np.array(t["pos"][:2])
    from scipy.spatial.transform import Rotation
    width = 0.085 * (1.0 - float(meas[g]))  # Robotiq 2F-85: 85 mm stroke; closure 0 open .. 1 closed
    hand_rot = Rotation.from_euler("xyz", cart[g, 3:6]).as_matrix()
    closing = hand_rot[:, 1]  # finger closing axis in the world
    yaw = float(np.arctan2(closing[1], closing[0])) - np.pi / 2  # box y-axis along the closing axis
    mesh_file, used_asset = None, None
    if assets is not None:
        mesh_file, used_asset = prepare_asset(assets, ep, step["object"], closing, width, ep)
        if mesh_file is not None:
            table_top = float(tcp[g, 2] - used_asset["half_h"])
    model = build_model(menagerie, table_top, tcp[g], step["object"], dest_xy, step["relation"], dest_noun, width=width, yaw=yaw,
                        mesh_file=mesh_file)
    data = mujoco.MjData(model)
    arm = [model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
    data.qpos[arm] = q[0]
    data.ctrl[:7] = q[0]
    data.ctrl[7] = 255 * cmd[0]  # Robotiq: 0 open .. 255 closed
    for _ in range(100):  # settle objects
        mujoco.mj_step(model, data)
    obj = model.body("obj").id
    pinch = model.site("g_pinch").id
    pad_bodies = {b for b in range(model.nbody) if model.body(b).name.startswith("g_") and ("pad" in model.body(b).name or "follower" in model.body(b).name)}
    left = {b for b in pad_bodies if "left" in model.body(b).name}
    right = {b for b in pad_bodies if "right" in model.body(b).name}
    obj_geom = model.geom("obj_geom").id
    dest_box = None
    if dest_xy is not None:
        dest_box = np.array([[dest_xy[0] - 0.07, dest_xy[1] - 0.07, table_top], [dest_xy[0] + 0.07, dest_xy[1] + 0.07, table_top + 0.07]])
    steps_per_frame = int(round((1 / 15.0) / model.opt.timestep))
    harness = StepHarness(step)
    trace_obj = []
    for i in range(len(q)):
        nxt = q[min(i + 1, len(q) - 1)]
        for s in range(steps_per_frame):
            a = s / steps_per_frame
            data.ctrl[:7] = (1 - a) * q[i] + a * nxt
            data.ctrl[7] = 255 * cmd[i]
            mujoco.mj_step(model, data)
        touching = set()
        for c in data.contact[: data.ncon]:
            for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if ga == obj_geom:
                    touching.add(model.geom_bodyid[gb])
        grasped = bool(touching & left) and bool(touching & right)
        tcp_sim = data.site_xpos[pinch].copy()
        pos = data.xpos[obj].copy()
        trace_obj.append(pos)
        state = {"t": i / 15.0, "gripper": {"tcp": tcp_sim, "closed_cmd": bool(closed[i]), "blocked": None},
                 "objects": {step["object"]: {"pos": pos, "aabb": None, "grasped": grasped}},
                 "support_z": table_top}
        if step["destination"]:
            state["objects"][step["destination"]] = {"pos": None if dest_box is None else dest_box.mean(0), "aabb": dest_box, "grasped": False}
        harness.update(state)
    summary = harness.trace.summary()
    trace_obj = np.array(trace_obj)
    return dict(episode=ep, object=step["object"], width_m=round(width, 3), asset=used_asset, relation=step["relation"], destination=step["destination"],
                stages=[e["stage"] for e in summary["events"]], event_t=[e["t"] for e in summary["events"]],
                success=summary["success"], lift_max_m=float(trace_obj[:, 2].max() - trace_obj[0, 2]),
                final_obj=trace_obj[-1].round(3).tolist(), dest_xy=None if dest_xy is None else dest_xy.round(3).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--droid", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--triangulated", type=Path, required=True)
    parser.add_argument("--menagerie", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("data/sim_replay.json"))
    parser.add_argument("--assets", type=Path, help="SAM 3D assets root: use trustworthy shapes for the grasped object")
    parser.add_argument("--dest", choices=["vision", "release"], default="vision", help="destination from triangulation or the release point")
    args = parser.parse_args()
    tri = json.loads(args.triangulated.expanduser().read_text())
    rows = []
    for ep in args.episodes:
        r = run_episode(args.droid.expanduser(), args.tasks, tri, args.menagerie, ep,
                        assets=args.assets.expanduser() if args.assets else None, dest_mode=args.dest)
        rows.append(r)
        print(json.dumps(r), flush=True)
    args.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
