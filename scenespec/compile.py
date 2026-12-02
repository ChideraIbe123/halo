"""The trusted compiler: scene spec v0 to a MuJoCo model, through rl-gym's build_model. Needs mujoco.

Robot, table, friction, collision flags and solver options come from build_model and are not reachable from a
spec. The compiler refuses a spec it cannot build exactly as written.
"""
import mujoco
import numpy as np

from scenespec.sim.src.rlgym.harness import p_inside, p_on_top
from scenespec.sim.src.rlgym.sim_replay import build_model, mass_for

TABLE_TOP_M = 0.02
DENSITY_KG_M3 = 400.0           # household objects are mostly hollow or light; mass is derived, never model-chosen
MASS_KG = (0.005, 0.5)
RELATION = {"container": "inside", "surface": "on_top"}
OBJECT_BODY, OBJECT_GEOM, TARGET_BODY, TABLE_GEOM = "obj", "obj_geom", "dest", "table"


def object_mass_kg(spec):
    lx, ly, lz = spec.object.size_m
    return min(MASS_KG[1], max(MASS_KG[0], DENSITY_KG_M3 * lx * ly * lz))


def build_scene_spec(spec, menagerie):
    """The editable MjSpec of a scene. Raises ValueError where build_model would silently change the spec."""
    lx, ly, lz = spec.object.size_m
    if ly > 0.08:
        raise ValueError(f"object width {ly} m is over 0.08 m, which build_model clamps")
    t = spec.target
    scene = build_model(menagerie, TABLE_TOP_M, list(spec.object.xy_m), None, list(t.xy_m), RELATION[t.kind], None, width=ly, yaw=spec.object.yaw_rad, half_h=lz / 2,
                        length=lx, mass_scale=object_mass_kg(spec) / mass_for(None), dest_params=dict(dest_half=t.half_m, dest_height=t.height_m, dest_round=t.footprint == "round"),
                        return_spec=True)
    if t.kind == "surface":
        # build_model's support is a fixed 16 x 16 cm block; give it the spec's footprint and thickness
        (support,) = scene.body(TARGET_BODY).geoms
        support.pos = [0, 0, t.height_m / 2]
        if t.footprint == "round":
            support.type, support.size = mujoco.mjtGeom.mjGEOM_CYLINDER, [t.half_m, t.height_m / 2, 0]
        else:
            support.type, support.size = mujoco.mjtGeom.mjGEOM_BOX, [t.half_m, t.half_m, t.height_m / 2]
    return scene


def build_scene(spec, menagerie):
    """The compiled MjModel of a scene."""
    return build_scene_spec(spec, menagerie).compile()


def body_aabb(model, data, body):
    """World-frame axis-aligned box [low, high] of a body's geoms, from MuJoCo's local boxes turned by the geom poses."""
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    points = [(corners * model.geom_aabb[g, 3:] + model.geom_aabb[g, :3]) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
              for g in range(model.ngeom) if model.geom_bodyid[g] == body]
    world = np.concatenate(points)
    return np.array([world.min(0), world.max(0)])


def goal_reached(model, data, relation):
    """Whether the object rests in ("in") or on ("on") the target, by rl-gym's placement rules on the real geometry."""
    obj, dest = model.body(OBJECT_BODY).id, model.body(TARGET_BODY).id
    state = {"objects": {OBJECT_BODY: {"pos": data.xpos[obj].copy(), "aabb": body_aabb(model, data, obj)},
                         TARGET_BODY: {"pos": data.xpos[dest].copy(), "aabb": body_aabb(model, data, dest)}}}
    return (p_inside if relation == "in" else p_on_top)(state, OBJECT_BODY, TARGET_BODY)
