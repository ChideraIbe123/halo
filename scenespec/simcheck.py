"""Checker stage 3: the scene compiles, is what the compiler builds and nothing else, and comes to rest. Needs mujoco.

`verify_model_integrity` is the guard against a scene that passes by cheating: collisions switched off, a weld
holding the object, changed gravity. A spec cannot express those, so the guard is tested on tampered models.
"""
import mujoco
import numpy as np

from scenespec.compile import OBJECT_BODY, TABLE_GEOM, TARGET_BODY, TABLE_TOP_M, build_scene, goal_reached

HOME_Q = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)
SETTLE_S = 1.5
MAX_START_PENETRATION_M = 0.002
MAX_SETTLE_SLIDE_M = 0.01
MAX_SETTLE_DROP_M = 0.005
MAX_SETTLE_TILT_DEG = 10.0
MAX_REST_SPEED_M_S = 0.01
GRAVITY = (0.0, 0.0, -9.81)


def verify_model_integrity(model):
    """Reasons a compiled model is not a plain trusted scene; empty when it is."""
    problems = []
    obj, dest = model.body(OBJECT_BODY).id, model.body(TARGET_BODY).id
    scene_bodies = {obj, dest}
    for g in range(model.ngeom):
        if (model.geom_bodyid[g] in scene_bodies or model.geom(g).name == TABLE_GEOM) and (model.geom_contype[g] != 1 or model.geom_conaffinity[g] != 1):
            problems.append(f"collisions changed on geom {g} ({model.geom(g).name or 'unnamed'})")
    for e in range(model.neq):
        # weld and connect tie two bodies (named directly or through sites); any that touches a scene body is a cheat
        if int(model.eq_type[e]) in (int(mujoco.mjtEq.mjEQ_WELD), int(mujoco.mjtEq.mjEQ_CONNECT)):
            ids = (int(model.eq_obj1id[e]), int(model.eq_obj2id[e]))
            bodies = {int(model.site_bodyid[i]) for i in ids} if int(model.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE) else set(ids)
            if bodies & scene_bodies:
                problems.append(f"equality constraint {e} holds a scene body")
    if model.body_jntnum[obj] != 1 or model.jnt_type[model.body_jntadr[obj]] != mujoco.mjtJoint.mjJNT_FREE:
        problems.append("the object is not one free body")
    if model.body_jntnum[dest] != 0 or model.body_parentid[dest] != 0 or model.body_parentid[obj] != 0:
        problems.append("the target or the object is attached to something")
    if not np.allclose(model.opt.gravity, GRAVITY):
        problems.append(f"gravity is {model.opt.gravity.tolist()}")
    if model.opt.disableflags != 0:
        problems.append(f"physics features disabled (flags {int(model.opt.disableflags)})")
    if model.body_gravcomp[obj] != 0:
        problems.append("gravity compensation on the object")
    return problems


def _deepest_scene_penetration(model, data):
    """Deepest penetration (positive metres) of any contact that involves the object or the target, table included."""
    scene = {model.body(OBJECT_BODY).id, model.body(TARGET_BODY).id}
    depth = 0.0
    for contact in data.contact[: data.ncon]:
        if {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])} & scene:
            depth = max(depth, -float(contact.dist))
    return depth


def _touching(model, data, body_a, bodies_b):
    for contact in data.contact[: data.ncon]:
        pair = (int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2]))
        if (pair[0] == body_a and pair[1] in bodies_b) or (pair[1] == body_a and pair[0] in bodies_b):
            return True
    return False


def check_model(model, relation):
    """Stage 3 on a compiled model: {check name: bool} plus the measurements behind them."""
    data = mujoco.MjData(model)
    obj, dest = model.body(OBJECT_BODY).id, model.body(TARGET_BODY).id
    robot = {b for b in range(model.nbody) if b not in (0, obj, dest)}
    data.qpos[:7] = HOME_Q
    data.ctrl[:7] = HOME_Q
    mujoco.mj_forward(model, data)
    problems = verify_model_integrity(model)
    checks = {"model_is_trusted": not problems,
              "no_penetration_at_start": _deepest_scene_penetration(model, data) <= MAX_START_PENETRATION_M,
              "object_clear_of_target_at_start": not _touching(model, data, obj, {dest}),
              "robot_clear_of_scene_at_start": not (_touching(model, data, obj, robot) or _touching(model, data, dest, robot)),
              "not_in_goal_at_start": goal_reached(model, data, relation) is False}
    start, start_up = data.xpos[obj].copy(), data.xmat[obj].reshape(3, 3)[:, 2].copy()
    for _ in range(int(SETTLE_S / model.opt.timestep)):
        mujoco.mj_step(model, data)
    end = data.xpos[obj]
    tilt = float(np.degrees(np.arccos(np.clip(start_up @ data.xmat[obj].reshape(3, 3)[:, 2], -1, 1))))
    speed = float(np.linalg.norm(data.cvel[obj][3:]))
    measured = dict(slide_m=float(np.linalg.norm(end[:2] - start[:2])), drop_m=float(start[2] - end[2]), tilt_deg=tilt, rest_speed_m_s=speed,
                    penetration_m=_deepest_scene_penetration(model, data), integrity_problems=problems)
    checks.update({"object_stays_put": measured["slide_m"] <= MAX_SETTLE_SLIDE_M and measured["drop_m"] <= MAX_SETTLE_DROP_M and tilt <= MAX_SETTLE_TILT_DEG,
                   "object_at_rest": speed <= MAX_REST_SPEED_M_S,
                   "object_on_table": end[2] > TABLE_TOP_M and _touching(model, data, obj, {0}),
                   "no_penetration_at_rest": measured["penetration_m"] <= MAX_START_PENETRATION_M,
                   "not_in_goal_at_rest": goal_reached(model, data, relation) is False})
    return {name: bool(value) for name, value in checks.items()}, measured


def check_sim(spec, relation, menagerie):
    """Stage 3 for a spec: compiles, then check_model. A spec the compiler refuses fails `compiles`."""
    try:
        model = build_scene(spec, menagerie)
    except (ValueError, mujoco.FatalError) as error:
        return {"compiles": False}, dict(error=str(error))
    checks, measured = check_model(model, relation)
    return {"compiles": True, **checks}, measured
