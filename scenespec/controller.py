"""Checker stage 4: a fixed, trusted pick-and-place controller tries the task in the compiled scene. Needs mujoco.

The controller is scripted and open loop: a straight-line fingertip path (approach, descend, close, lift, carry,
lower, open, retreat) solved by inverse kinematics with a top-down grasp turned to the object's yaw. It reads only
the spec and the task relation. Nothing in a spec can change the controller, the robot or the success test.
"""
import math

import mujoco
import numpy as np

from scenespec.compile import OBJECT_BODY, TABLE_TOP_M, TARGET_BODY, build_scene, goal_reached
from scenespec.geometry import WALL_M
from scenespec.sim.src.rlgym.convert_pose_dataset import ik_trajectory
from scenespec.sim.src.rlgym.robots import load
from scenespec.simcheck import HOME_Q

FPS = 15                         # controller frames per second; joint targets are interpolated to the physics step
GRIPPER_CLOSED, GRIPPER_TRAVEL_S = 255.0, 0.5
GRASP_BELOW_TOP_M = 0.035        # how far below the object's top the fingertips close, for a tall object
MIN_GRASP_HEIGHT_M = 0.006       # fingertips never go closer than this to the table
FINGER_REACH_BELOW_PINCH_M = 0.02
CLEARANCE_M = 0.04               # the carried object's underside clears the target's top by this
MIN_LIFT_M = 0.15
WIDE_ENOUGH_FOR_GRIPPER_M = 0.065   # inner half-width of a container the open gripper can reach into
MAX_IK_MISS_M = 0.002
LIFTED_M = 0.02
REST_SPEED_M_S = 0.02
# seconds per leg: approach, above, descend, wait, close, lift, carry, lower, wait, open, retreat, settle. The two
# waits let the position-controlled arm arrive before the fingers move: without them it was still 17 mm high when
# the fingers closed, which missed anything thin.
LEG_S = (1.5, 1.0, 1.5, 0.8, 1.0, 1.2, 2.0, 1.5, 0.6, 1.0, 1.0, 1.5)


def plan(spec, relation):
    """Fingertip positions and gripper commands per frame, and the frame indices the result is read at."""
    lx, ly, lz = spec.object.size_m
    ox, oy = spec.object.xy_m
    tx, ty = spec.target.xy_m
    grasp_h = max(lz / 2, lz - GRASP_BELOW_TOP_M, MIN_GRASP_HEIGHT_M)
    top = spec.target.height_m
    if relation == "on":
        bottom = top + 0.005
    elif spec.target.half_m >= WIDE_ENOUGH_FOR_GRIPPER_M:
        bottom = 2 * WALL_M + 0.015                                        # reach in and set it near the floor
    else:
        bottom = max(2 * WALL_M + 0.015, top + 0.005 + FINGER_REACH_BELOW_PINCH_M - grasp_h)   # fingers stay above the rim
    lift = max(MIN_LIFT_M, top + CLEARANCE_M + grasp_h)
    z = lambda h: TABLE_TOP_M + h      # noqa: E731
    grasp, release = (ox, oy, z(grasp_h)), (tx, ty, z(bottom + grasp_h))
    legs = [((ox, oy, z(lift + 0.05)), 0), ((ox, oy, z(lift)), 0), (grasp, 0), (grasp, 0), (grasp, 1), ((ox, oy, z(lift)), 1),
            ((tx, ty, z(lift)), 1), (release, 1), (release, 1), (release, 0), ((tx, ty, z(lift)), 0), ((tx, ty, z(lift)), 0)]
    start = (0.35, 0.0, z(0.35))
    positions, grip, marks = [np.array(start, float)], [0.0], []
    previous = np.array(start, float)
    for (point, closed), seconds in zip(legs, LEG_S):
        frames = max(1, round(seconds * FPS))
        for k in range(1, frames + 1):
            positions.append(previous + (np.array(point, float) - previous) * k / frames)
            grip.append(float(closed))
        previous = np.array(point, float)
        marks.append(len(positions) - 1)
    return np.array(positions), np.array(grip), dict(lifted=marks[5], carried=marks[6], end=marks[11])


def run_controller(model, spec, relation, on_frame=None):
    """Stage 4 on a compiled model: {check name: bool} and the measurements behind them. `on_frame(model, data)` is
    called once per control frame, for recording a clip; it must not change the simulation."""
    profile = dict(load(), home_q=list(HOME_Q))
    positions, grip, marks = plan(spec, relation)
    # fingers down, closing across the object's width. The gripper is symmetric, so the grasp half a turn round is
    # the same grasp: take whichever keeps every joint inside its limits.
    solved = None
    for yaw in (spec.object.yaw_rad, spec.object.yaw_rad + math.pi):
        c, s = math.cos(yaw), math.sin(yaw)
        down = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])
        joints, miss, _, outside = ik_trajectory(model, mujoco.MjData(model), profile, positions, [down] * len(positions))
        if float(miss.max()) <= MAX_IK_MISS_M and outside == 0:
            solved = joints
            break
    if solved is None:
        return {"path_reachable": False}, dict(ik_miss_m=float(miss.max()), frames_outside_joint_limits=outside)
    joints = solved
    data = mujoco.MjData(model)
    obj = model.body(OBJECT_BODY).id
    robot = {b for b in range(model.nbody) if b not in (0, obj, model.body(TARGET_BODY).id)}
    data.qpos[:7] = joints[0]
    data.ctrl[:7] = joints[0]
    mujoco.mj_forward(model, data)
    substeps = round(1.0 / FPS / model.opt.timestep)
    gripper, height = 0.0, {}
    start_z = None
    for t in range(1, len(joints)):
        for k in range(1, substeps + 1):
            data.ctrl[:7] = joints[t - 1] + (joints[t] - joints[t - 1]) * k / substeps
            gripper += float(np.clip(grip[t] * GRIPPER_CLOSED - gripper, -1, 1)) * GRIPPER_CLOSED * model.opt.timestep / GRIPPER_TRAVEL_S if gripper != grip[t] * GRIPPER_CLOSED else 0.0
            gripper = float(np.clip(gripper, 0.0, GRIPPER_CLOSED))
            data.ctrl[7] = gripper
            mujoco.mj_step(model, data)
        if on_frame is not None:
            on_frame(model, data)
        if start_z is None:
            start_z = float(data.xpos[obj][2])
        if t in marks.values():
            height[t] = float(data.xpos[obj][2])
    touching_robot = any({int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])} & robot and obj in (int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2]))
                         for con in data.contact[: data.ncon])
    speed = float(np.linalg.norm(data.cvel[obj][3:]))
    measured = dict(ik_miss_m=float(miss.max()), lifted_m=height[marks["lifted"]] - start_z, carried_m=height[marks["carried"]] - start_z, rest_speed_m_s=speed,
                    end_xyz=[round(float(v), 4) for v in data.xpos[obj]])
    checks = {"path_reachable": True, "object_lifted": measured["lifted_m"] > LIFTED_M, "object_carried": measured["carried_m"] > LIFTED_M,
              "goal_reached": goal_reached(model, data, relation) is True, "object_released": not touching_robot, "object_at_rest": speed <= REST_SPEED_M_S}
    return {name: bool(value) for name, value in checks.items()}, measured


def check_controller(spec, relation, menagerie):
    """Stage 4 for a spec."""
    return run_controller(build_scene(spec, menagerie), spec, relation)
