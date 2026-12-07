"""Policy test (an extension; DECISIONS.md, 2026-12-07): recordings of the scripted controller and closed-loop runs of
a learned policy in the same compiled scenes. Needs mujoco. Nothing here changes the checker or the controller.

State, read from the simulator at each control frame (15 a second), 24 numbers:
  gripper   fingertip position (3), cos and sin of twice its yaw (2), opening (1: the finger actuator's length, 0 open)
  object    position (3), cos and sin of twice its yaw (2), its up axis z (1), size from the scene spec (3)
  target    xy (2), half-width (1), height (1), container flag (1), round flag (1)
  derived   object minus fingertip (3)   [from the numbers above; the network also gets target-minus-fingertip xy and
            target-minus-object xy, built in `features`]
Action, 6 numbers: the next commanded fingertip position (3), cos and sin of twice the commanded yaw (2), close (1).
The gripper is symmetric, so yaw is used modulo half a turn.
"""
import math

import mujoco
import numpy as np

from scenespec.compile import OBJECT_BODY, TARGET_BODY, goal_reached
from scenespec.controller import FPS, GRIPPER_CLOSED, GRIPPER_TRAVEL_S, LIFTED_M, MAX_IK_MISS_M, REST_SPEED_M_S, plan, run_controller
from scenespec.sim.src.rlgym.convert_pose_dataset import ik_trajectory
from scenespec.sim.src.rlgym.robots import load
from scenespec.simcheck import HOME_Q

STATE, ACTION = 24, 6
HORIZON_FACTOR = 1.25            # a learned policy gets this many times the scripted episode's frames
CARRIED_FRACTION = 0.5           # "carried": lifted while closer to the target than this fraction of the start distance
MAX_STEP_M = 0.05                # the low-level layer never accepts a commanded jump of more than this per frame


def down(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.diag([1.0, -1.0, -1.0])


def read_state(model, data, spec, ids):
    site, obj, actuator = ids
    tcp, rot = data.site_xpos[site], data.site_xmat[site].reshape(3, 3)
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    o_rot = data.xmat[obj].reshape(3, 3)
    o_yaw = math.atan2(o_rot[1, 0], o_rot[0, 0])
    t = spec.target
    return np.array([*tcp, math.cos(2 * yaw), math.sin(2 * yaw), float(data.actuator_length[actuator]),
                     *data.xpos[obj], math.cos(2 * o_yaw), math.sin(2 * o_yaw), o_rot[2, 2], *spec.object.size_m,
                     *t.xy_m, t.half_m, t.height_m, float(t.kind == "container"), float(t.footprint == "round"),
                     *(data.xpos[obj] - tcp)], dtype=np.float32)


def features(states):
    """Network input: the state plus target-minus-fingertip xy and target-minus-object xy."""
    states = np.asarray(states, dtype=np.float32)
    return np.concatenate([states, states[..., 15:17] - states[..., 0:2], states[..., 15:17] - states[..., 6:8]], axis=-1)


def ids_of(model):
    profile = dict(load(), home_q=list(HOME_Q))
    return profile, (model.site(profile["tcp_site_full"]).id, model.body(OBJECT_BODY).id, 7)


def record(model, spec, relation):
    """Replay the scripted controller (scenespec/controller.py, unchanged) and record every control frame.
    Returns (checks, states [T, 24], actions [T, 6]); the arrays are None when the path is not reachable."""
    positions, grip, _ = plan(spec, relation)
    _, ids = ids_of(model)
    states = []
    checks, _ = run_controller(model, spec, relation, on_frame=lambda m, d: states.append(read_state(m, d, spec, ids)))
    if not checks.get("path_reachable"):
        return checks, None, None
    assert len(states) == len(positions) - 1
    yaw2 = (math.cos(2 * spec.object.yaw_rad), math.sin(2 * spec.object.yaw_rad))
    # the state after frame t is paired with the command of frame t + 1; the last frame has no next command
    actions = np.array([[*positions[t + 1], *yaw2, grip[t + 1]] for t in range(1, len(positions) - 1)], dtype=np.float32)
    return checks, np.array(states[:-1]), actions


def scripted_reset(model, spec, relation):
    """The joint angles the scripted controller starts from (its own inverse kinematics and its own choice between
    the grasp yaw and half a turn round), or None when its path is not reachable. Only the first frame is used."""
    profile, _ = ids_of(model)
    positions, _, _ = plan(spec, relation)
    for yaw in (spec.object.yaw_rad, spec.object.yaw_rad + math.pi):
        joints, miss, _, outside = ik_trajectory(model, mujoco.MjData(model), profile, positions, [down(yaw)] * len(positions))
        if float(miss.max()) <= MAX_IK_MISS_M and outside == 0:
            return joints[0], yaw, len(positions)
    return None


def run_policy(model, spec, relation, act, on_frame=None):
    """Closed loop: each control frame the policy reads the state and commands the next fingertip pose and the gripper;
    a low-level layer turns the pose into joint targets by inverse kinematics from the last joint target. `act(state)`
    returns the 6 action numbers. Success is the stage 4 test: lifted, carried, goal reached, released, at rest."""
    reset = scripted_reset(model, spec, relation)
    if reset is None:
        return {"path_reachable": False}, {}
    q, yaw, frames = reset
    profile, ids = ids_of(model)
    site, obj, _ = ids
    scratch, data = mujoco.MjData(model), mujoco.MjData(model)
    robot = {b for b in range(model.nbody) if b not in (0, obj, model.body(TARGET_BODY).id)}
    data.qpos[:7] = q
    data.ctrl[:7] = q
    mujoco.mj_forward(model, data)
    substeps = round(1.0 / FPS / model.opt.timestep)
    start, target_xy = data.xpos[obj].copy(), np.array(spec.target.xy_m)
    start_gap = float(np.linalg.norm(start[:2] - target_xy))
    gripper, lifted, carried, last = 0.0, False, False, data.site_xpos[site].copy()
    for _ in range(round(frames * HORIZON_FACTOR)):
        a = np.asarray(act(read_state(model, data, spec, ids)), dtype=float)
        step = a[:3] - last
        distance = float(np.linalg.norm(step))
        point = last + step * min(1.0, MAX_STEP_M / distance) if distance > 0 else last
        wanted = math.atan2(a[4], a[3]) / 2
        yaw = min((wanted + k * math.pi for k in (-2, -1, 0, 1, 2)), key=lambda v: abs(v - yaw))          # the same grasp, nearest turn
        nxt = ik_trajectory(model, scratch, dict(profile, home_q=list(q)), [point], [down(yaw)])[0][0]
        nxt = q + (nxt - q + np.pi) % (2 * np.pi) - np.pi
        closed = float(a[5] > 0.5)
        for k in range(1, substeps + 1):
            data.ctrl[:7] = q + (nxt - q) * k / substeps
            gripper += float(np.clip(closed * GRIPPER_CLOSED - gripper, -1, 1)) * GRIPPER_CLOSED * model.opt.timestep / GRIPPER_TRAVEL_S if gripper != closed * GRIPPER_CLOSED else 0.0
            gripper = float(np.clip(gripper, 0.0, GRIPPER_CLOSED))
            data.ctrl[7] = gripper
            mujoco.mj_step(model, data)
        q, last = nxt, point
        if on_frame is not None:
            on_frame(model, data)
        gain = float(data.xpos[obj][2] - start[2])
        lifted = lifted or gain > LIFTED_M
        carried = carried or (gain > LIFTED_M and float(np.linalg.norm(data.xpos[obj][:2] - target_xy)) < CARRIED_FRACTION * start_gap)
    touching = any({int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])} & robot and obj in (int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])) for c in data.contact[: data.ncon])
    speed = float(np.linalg.norm(data.cvel[obj][3:]))
    checks = {"path_reachable": True, "object_lifted": lifted, "object_carried": carried, "goal_reached": goal_reached(model, data, relation) is True,
              "object_released": not touching, "object_at_rest": speed <= REST_SPEED_M_S}
    return {k: bool(v) for k, v in checks.items()}, dict(end_xyz=[round(float(v), 4) for v in data.xpos[obj]])


class Mlp:
    """The trained network as plain numpy, for the simulator workers (no torch needed there)."""

    def __init__(self, weights):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.layers = len([k for k in self.w if k.startswith("w")])

    def __call__(self, state):
        x = (features(state) - self.w["in_mean"]) / self.w["in_std"]
        for k in range(self.layers):
            x = x @ self.w[f"w{k}"].T + self.w[f"b{k}"]
            if k < self.layers - 1:
                x = np.maximum(x, 0)
        out = x * self.w["out_std"] + self.w["out_mean"]
        return np.array([*(out[:3] + state[:3]), out[3], out[4], 1.0 / (1.0 + math.exp(-min(30.0, max(-30.0, float(x[5])))))])
