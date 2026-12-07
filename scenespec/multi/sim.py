"""Compiler and checker stages 3 and 4 for spec v1. Needs mujoco.

The scene is built by the same trusted build_model as v0: the first task object is its object body, every other
object is one of its free extra boxes. Stage 3: the scene compiles, is a plain trusted scene, and every object comes
to rest where it was put. Stage 4, reported apart: the scripted arm of v0 picks each task object in order and sets
it down at its place in the target; clutter must stay where it is.
"""
import itertools
import math

import mujoco
import numpy as np

from scenespec.compile import DENSITY_KG_M3, MASS_KG, RELATION, TABLE_GEOM, TABLE_TOP_M, TARGET_BODY, body_aabb
from scenespec.controller import (CLEARANCE_M, FINGER_REACH_BELOW_PINCH_M, FPS, GRASP_BELOW_TOP_M, GRIPPER_CLOSED, GRIPPER_TRAVEL_S, LEG_S, LIFTED_M, MAX_IK_MISS_M, MIN_GRASP_HEIGHT_M, MIN_LIFT_M, REST_SPEED_M_S,
                                  WIDE_ENOUGH_FOR_GRIPPER_M)
from scenespec.geometry import WALL_M
from scenespec.multi.geometry import placements
from scenespec.sim.src.rlgym.convert_pose_dataset import ik_trajectory
from scenespec.sim.src.rlgym.harness import p_inside, p_on_top
from scenespec.sim.src.rlgym.robots import load
from scenespec.sim.src.rlgym.sim_replay import build_model, mass_for
from scenespec.simcheck import GRAVITY, HOME_Q, MAX_REST_SPEED_M_S, MAX_SETTLE_DROP_M, MAX_SETTLE_SLIDE_M, MAX_SETTLE_TILT_DEG, MAX_START_PENETRATION_M, SETTLE_S

CLUTTER_MAY_MOVE_M = 0.03        # stage 4: a clutter object further than this from its start was knocked away
TRANSIT_S = 2.0                  # stage 4: seconds to move from one set-down to the next pick


def mass_kg(o):
    lx, ly, lz = o.size_m
    return min(MASS_KG[1], max(MASS_KG[0], DENSITY_KG_M3 * lx * ly * lz))


def body_names(spec):
    """{object name: body name}: the first task object is build_model's object, the others its extra boxes in spec order."""
    first = spec.task_objects[0]
    rest = [o.name for o in spec.objects if o.name != first]
    return {first: "obj", **{name: f"extra{k}" for k, name in enumerate(rest)}}


def build_scene_spec(spec, menagerie):
    """The editable MjSpec of a v1 scene. Raises ValueError where build_model would silently change the spec."""
    bodies, t = body_names(spec), spec.target
    first = spec.by_name(spec.task_objects[0])
    lx, ly, lz = first.size_m
    if ly > 0.08:
        raise ValueError(f"object width {ly} m is over 0.08 m, which build_model clamps")
    extras = [dict(size=list(o.size_m), xy=list(o.xy_m), yaw=o.yaw_rad, mass=mass_kg(o)) for o in sorted((o for o in spec.objects if o.name != first.name), key=lambda o: int(bodies[o.name][5:]))]
    scene = build_model(menagerie, TABLE_TOP_M, list(first.xy_m), None, list(t.xy_m), RELATION[t.kind], None, width=ly, yaw=first.yaw_rad, half_h=lz / 2, length=lx, mass_scale=mass_kg(first) / mass_for(None),
                        dest_params=dict(dest_half=t.half_m, dest_height=t.height_m, dest_round=t.footprint == "round"), extra_objects=extras, return_spec=True)
    if t.kind == "surface":
        (support,) = scene.body(TARGET_BODY).geoms
        support.pos = [0, 0, t.height_m / 2]
        if t.footprint == "round":
            support.type, support.size = mujoco.mjtGeom.mjGEOM_CYLINDER, [t.half_m, t.height_m / 2, 0]
        else:
            support.type, support.size = mujoco.mjtGeom.mjGEOM_BOX, [t.half_m, t.half_m, t.height_m / 2]
    return scene


def build_scene(spec, menagerie):
    """The compiled MjModel of a v1 scene."""
    return build_scene_spec(spec, menagerie).compile()


def in_goal(model, data, body, relation):
    dest = model.body(TARGET_BODY).id
    state = {"objects": {"o": {"pos": data.xpos[body].copy(), "aabb": body_aabb(model, data, body)}, TARGET_BODY: {"pos": data.xpos[dest].copy(), "aabb": body_aabb(model, data, dest)}}}
    return (p_inside if relation == "in" else p_on_top)(state, "o", TARGET_BODY)


def integrity(model, objects):
    problems, dest = [], model.body(TARGET_BODY).id
    scene = set(objects) | {dest}
    for g in range(model.ngeom):
        if (model.geom_bodyid[g] in scene or model.geom(g).name == TABLE_GEOM) and (model.geom_contype[g] != 1 or model.geom_conaffinity[g] != 1):
            problems.append(f"collisions changed on geom {g}")
    for e in range(model.neq):
        if int(model.eq_type[e]) in (int(mujoco.mjtEq.mjEQ_WELD), int(mujoco.mjtEq.mjEQ_CONNECT)):
            ids = (int(model.eq_obj1id[e]), int(model.eq_obj2id[e]))
            tied = {int(model.site_bodyid[i]) for i in ids} if int(model.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE) else set(ids)
            if tied & scene:
                problems.append(f"equality constraint {e} holds a scene body")
    for b in objects:
        if model.body_jntnum[b] != 1 or model.jnt_type[model.body_jntadr[b]] != mujoco.mjtJoint.mjJNT_FREE or model.body_parentid[b] != 0 or model.body_gravcomp[b] != 0:
            problems.append(f"object body {b} is not one free body")
    if model.body_jntnum[dest] != 0 or model.body_parentid[dest] != 0:
        problems.append("the target is attached to something")
    if not np.allclose(model.opt.gravity, GRAVITY) or model.opt.disableflags != 0:
        problems.append("gravity or physics flags changed")
    return problems


def contacts(model, data):
    return [(int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2]), -float(c.dist)) for c in data.contact[: data.ncon]]


def check_model(model, spec, relation):
    """Stage 3 on a compiled model: {check name: bool} and the measurements behind them."""
    data = mujoco.MjData(model)
    objects = {name: model.body(body).id for name, body in body_names(spec).items()}
    ids, dest = set(objects.values()), model.body(TARGET_BODY).id
    robot = {b for b in range(model.nbody) if b != 0 and b not in ids and b != dest}
    data.qpos[:7] = HOME_Q
    data.ctrl[:7] = HOME_Q
    mujoco.mj_forward(model, data)
    problems = integrity(model, ids)
    scene = ids | {dest}
    start = contacts(model, data)
    checks = {"model_is_trusted": not problems,
              "no_penetration_at_start": max([d for a, b, d in start if {a, b} & scene] or [0.0]) <= MAX_START_PENETRATION_M,
              "objects_clear_of_target_and_each_other_at_start": not any(a in scene and b in scene for a, b, _ in start),
              "robot_clear_of_scene_at_start": not any(({a, b} & robot) and ({a, b} & scene) for a, b, _ in start),
              "not_in_goal_at_start": all(in_goal(model, data, b, relation) is False for b in ids)}
    pos0 = {b: data.xpos[b].copy() for b in ids}
    up0 = {b: data.xmat[b].reshape(3, 3)[:, 2].copy() for b in ids}
    for _ in range(int(SETTLE_S / model.opt.timestep)):
        mujoco.mj_step(model, data)
    rest = contacts(model, data)
    slide = max(float(np.linalg.norm(data.xpos[b][:2] - pos0[b][:2])) for b in ids)
    drop = max(float(pos0[b][2] - data.xpos[b][2]) for b in ids)
    tilt = max(float(np.degrees(np.arccos(np.clip(up0[b] @ data.xmat[b].reshape(3, 3)[:, 2], -1, 1)))) for b in ids)
    speed = max(float(np.linalg.norm(data.cvel[b][3:])) for b in ids)
    measured = dict(slide_m=slide, drop_m=drop, tilt_deg=tilt, rest_speed_m_s=speed, integrity_problems=problems)
    checks.update({"objects_stay_put": slide <= MAX_SETTLE_SLIDE_M and drop <= MAX_SETTLE_DROP_M and tilt <= MAX_SETTLE_TILT_DEG,
                   "objects_at_rest": speed <= MAX_REST_SPEED_M_S,
                   "objects_on_table": all(data.xpos[b][2] > TABLE_TOP_M and any({a, c} == {b, 0} for a, c, _ in rest) for b in ids),
                   "no_penetration_at_rest": max([d for a, b, d in rest if {a, b} & scene] or [0.0]) <= MAX_START_PENETRATION_M,
                   "not_in_goal_at_rest": all(in_goal(model, data, b, relation) is False for b in ids)})
    return {name: bool(value) for name, value in checks.items()}, measured


def check_sim(spec, relation, menagerie):
    """Stage 3 for a v1 spec."""
    try:
        model = build_scene(spec, menagerie)
    except (ValueError, mujoco.FatalError) as error:
        return {"compiles": False}, dict(error=str(error))
    checks, measured = check_model(model, spec, relation)
    return {"compiles": True, **checks}, measured


def plan(spec, relation):
    """Fingertip positions, gripper commands and grasp yaws per frame for every pick in order, and per pick the frame
    indices its result is read at. Each pick is the v0 controller's path; a transit leg joins two picks."""
    t = spec.target
    z = lambda h: TABLE_TOP_M + h      # noqa: E731
    previous = np.array((0.35, 0.0, z(0.35)), float)
    positions, grip, yaws, marks = [previous.copy()], [0.0], [spec.by_name(spec.task_objects[0]).yaw_rad], []
    for k, (name, (dx, dy)) in enumerate(zip(spec.task_objects, placements(spec))):
        o = spec.by_name(name)
        lz = o.size_m[2]
        (ox, oy), (tx, ty) = o.xy_m, (t.xy_m[0] + dx, t.xy_m[1] + dy)
        grasp_h = max(lz / 2, lz - GRASP_BELOW_TOP_M, MIN_GRASP_HEIGHT_M)
        top = t.height_m
        if relation == "on":
            bottom = top + 0.005
        elif t.half_m >= WIDE_ENOUGH_FOR_GRIPPER_M:
            bottom = 2 * WALL_M + 0.015
        else:
            bottom = max(2 * WALL_M + 0.015, top + 0.005 + FINGER_REACH_BELOW_PINCH_M - grasp_h)
        lift = max(MIN_LIFT_M, top + CLEARANCE_M + grasp_h)
        grasp, release = (ox, oy, z(grasp_h)), (tx, ty, z(bottom + grasp_h))
        legs = [((ox, oy, z(lift + 0.05)), 0), ((ox, oy, z(lift)), 0), (grasp, 0), (grasp, 0), (grasp, 1), ((ox, oy, z(lift)), 1), ((tx, ty, z(lift)), 1), (release, 1), (release, 1), (release, 0),
                ((tx, ty, z(lift)), 0), ((tx, ty, z(lift)), 0)]
        seconds = list(LEG_S)
        if k:
            seconds[0] = TRANSIT_S
        mark = []
        for j, ((point, closed), s) in enumerate(zip(legs, seconds)):
            frames = max(1, round(s * FPS))
            for f in range(1, frames + 1):
                positions.append(previous + (np.array(point, float) - previous) * f / frames)
                grip.append(float(closed))
                yaws.append(yaws[-1] + (o.yaw_rad - yaws[-1]) * f / frames if j == 0 else o.yaw_rad)      # the hand turns to the next object on the way to it
            previous = np.array(point, float)
            mark.append(len(positions) - 1)
        marks.append(dict(start=mark[0], lifted=mark[5], carried=mark[6], end=mark[11]))
    return np.array(positions), np.array(grip), np.array(yaws), marks


def run_controller(model, spec, relation, on_frame=None):
    """Stage 4 on a compiled v1 model: {check name: bool} and the measurements behind them."""
    profile = dict(load(), home_q=list(HOME_Q))
    positions, grip, yaws, marks = plan(spec, relation)
    first = [m["start"] for m in marks] + [len(positions)]
    solved = None
    for flips in itertools.product((0.0, math.pi), repeat=len(marks)):      # the gripper is symmetric: each grasp may be taken half a turn round
        turned = yaws.copy()
        for k, flip in enumerate(flips):
            turned[(0 if k == 0 else first[k - 1] + 1):] += flip - (flips[k - 1] if k else 0.0)
        down = [np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1.0]]) @ np.diag([1.0, -1.0, -1.0]) for y in turned]
        joints, miss, _, outside = ik_trajectory(model, mujoco.MjData(model), profile, positions, down)
        if float(miss.max()) <= MAX_IK_MISS_M and outside == 0:
            solved = joints
            break
    if solved is None:
        return {"path_reachable": False}, dict(ik_miss_m=float(miss.max()), frames_outside_joint_limits=outside)
    joints = solved
    data = mujoco.MjData(model)
    bodies = {name: model.body(body).id for name, body in body_names(spec).items()}
    task = [bodies[n] for n in spec.task_objects]
    clutter = [b for n, b in bodies.items() if n not in spec.task_objects]
    robot = {b for b in range(model.nbody) if b != 0 and b not in bodies.values() and b != model.body(TARGET_BODY).id}
    data.qpos[:7] = joints[0]
    data.ctrl[:7] = joints[0]
    mujoco.mj_forward(model, data)
    substeps = round(1.0 / FPS / model.opt.timestep)
    gripper, height, clutter_start = 0.0, {}, None
    for t in range(1, len(joints)):
        for k in range(1, substeps + 1):
            data.ctrl[:7] = joints[t - 1] + (joints[t] - joints[t - 1]) * k / substeps
            gripper += float(np.clip(grip[t] * GRIPPER_CLOSED - gripper, -1, 1)) * GRIPPER_CLOSED * model.opt.timestep / GRIPPER_TRAVEL_S if gripper != grip[t] * GRIPPER_CLOSED else 0.0
            gripper = float(np.clip(gripper, 0.0, GRIPPER_CLOSED))
            data.ctrl[7] = gripper
            mujoco.mj_step(model, data)
        if on_frame is not None:
            on_frame(model, data)
        if clutter_start is None:
            clutter_start = {b: data.xpos[b][:2].copy() for b in clutter}
        for i, m in enumerate(marks):
            for key in ("start", "lifted", "carried"):
                if t == m[key]:
                    height[i, key] = float(data.xpos[task[i]][2])
    touching = {b: any(({a, c} & robot) and b in (a, c) for a, c, _ in contacts(model, data)) for b in task}
    speed = max(float(np.linalg.norm(data.cvel[b][3:])) for b in task)
    lifted = [height[i, "lifted"] - height[i, "start"] for i in range(len(task))]
    carried = [height[i, "carried"] - height[i, "start"] for i in range(len(task))]
    moved = max([float(np.linalg.norm(data.xpos[b][:2] - clutter_start[b])) for b in clutter] or [0.0])
    measured = dict(ik_miss_m=float(miss.max()), lifted_m=lifted, carried_m=carried, rest_speed_m_s=speed, clutter_moved_m=moved,
                    in_goal=[in_goal(model, data, b, relation) is True for b in task])
    checks = {"path_reachable": True, "objects_lifted": all(v > LIFTED_M for v in lifted), "objects_carried": all(v > LIFTED_M for v in carried), "goal_reached": all(measured["in_goal"]),
              "objects_released": not any(touching.values()), "objects_at_rest": speed <= REST_SPEED_M_S,
              "clutter_stays": moved <= CLUTTER_MAY_MOVE_M and not any(in_goal(model, data, b, relation) is True for b in clutter)}
    return {name: bool(value) for name, value in checks.items()}, measured


def check_controller(spec, relation, menagerie):
    """Stage 4 for a v1 spec."""
    return run_controller(build_scene(spec, menagerie), spec, relation)
