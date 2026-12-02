"""Reward harness: evaluate a compiled task (step 1) on any stream of states (sim or real).

The harness is the product's core: the same task spec scores a policy rollout in simulation, a real
teleop demonstration, or a real policy rollout, so rewards and success are defined once.

State (one per timestep, a plain dict -- the contract every source implements):
  {"t": seconds,
   "gripper": {"tcp": xyz, "closed_cmd": bool, "blocked": bool | None},   # blocked = fingers stopped by an object
   "objects": {name: {"pos": xyz | None, "aabb": [lo, hi] | None, "grasped": bool | None}},
   "support_z": table / support height (m) or None}
Predicates (names as in compile_tasks.py): distance_lt, grasped, height_above_support_gt, inside, on_top,
displaced, not_grasped, dropped_off_table, timeout_s. A predicate whose inputs are unknown returns None
("can't tell"), never a silent False -- the harness reports how many steps were undecidable.

Evaluator: stages are gated (stage k can fire only after k-1) and fire once; reward = sum of fired stage
rewards (+ optional dense shaping towards the current stage); success = all stages fired AND all success predicates true for
`hold_s` (doing nothing must never succeed); failure = any failure predicate true. Output: a trace with per-step stage, reward, flags and events.
"""
from dataclasses import dataclass, field

import numpy as np


def _pos(state, name):
    if name == "gripper.tcp":
        return state["gripper"]["tcp"]
    obj = state["objects"].get(name)
    return None if obj is None else obj.get("pos")


def _aabb(state, name):
    obj = state["objects"].get(name)
    return None if obj is None else obj.get("aabb")


def p_distance_lt(state, a, b, d_m):
    """Distance from a to b's surface when b's axis-aligned box is known (a tall object grasped near its top is
    "reached" even though its centre is far below), else to b's centre."""
    pa, pb = _pos(state, a), _pos(state, b)
    if pa is None or pb is None:
        return None
    box = _aabb(state, b) if b != "gripper.tcp" else None
    if box is not None:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        return bool(np.linalg.norm(np.asarray(pa) - np.clip(pa, lo, hi)) < d_m)
    return bool(np.linalg.norm(np.asarray(pa) - np.asarray(pb)) < d_m)


def p_grasped(state, object, by=None):
    obj = state["objects"].get(object) or {}
    if obj.get("grasped") is not None:
        return bool(obj["grasped"])
    g = state["gripper"]
    if g.get("blocked") is None:
        return None
    return bool(g["closed_cmd"] and g["blocked"])


def p_not_grasped(state, object):
    """Let go of: not grasped, the gripper commanded open (when the command is known) AND no longer touching the
    robot (when the state tells). Losing the object while the
    gripper is still commanded closed is a drop, not a release (found by rlgym.fidelity: simulated objects slipping
    out mid-carry and landing on the table satisfied "on the table, not grasped")."""
    value = p_grasped(state, object)
    if value is None:
        return None
    if not value and state.get("gripper", {}).get("closed_cmd") is True:
        return False
    # nor is a thing let go of while it still touches the robot (when the state says so): a cup hanging on the OPEN
    # fingers and carried back up with them counted as released (DROID 3915, 2026-11-21)
    if not value and (state["objects"].get(object) or {}).get("touching_robot") is True:
        return False
    return not value


def p_height_above_support_gt(state, object, d_m):
    p = _pos(state, object)
    if p is None or state.get("support_z") is None:
        return None
    return bool(p[2] - state["support_z"] > d_m)


REST_TOL_M = 0.02      # "resting on": the object's underside within this of the surface
RIM_TOL_M = 0.002      # "below the rim" by more than the contract's contact tolerance


def _bottom(state, name):
    """Height of the object's underside (its box when known, else its centre) -- what rests on things."""
    box, p = _aabb(state, name), _pos(state, name)
    return float(box[0][2]) if box is not None else (None if p is None else float(p[2]))


def p_inside(state, object, region, margin_m=0.01):
    """Inside a container: the object's centre is over the container's footprint AND its underside is below the rim
    and not under the floor. The region's box is the container's real geometry (PackEnv), so its top is the rim.
    Until 2026-11-19 this tested the object's CENTRE against a padded box reaching 5 cm above the rim: a bottle
    standing ON a solid block and an object hovering over a bowl both counted as inside."""
    p, box, bottom = _pos(state, object), _aabb(state, region), _bottom(state, object)
    if p is None or box is None:
        return None
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    over = bool(np.all(p[:2] >= lo[:2] - margin_m) and np.all(p[:2] <= hi[:2] + margin_m))
    return bool(over and lo[2] - REST_TOL_M <= bottom < hi[2] - RIM_TOL_M)


def p_on_top(state, object, support, margin_m=0.01):
    """On a support: the object's centre is over the support's footprint and its underside is AT the support's top
    (within REST_TOL_M). When the object's extent is unknown only its centre can be tested (the old rule). Until
    2026-11-19 any centre no lower than 3 cm under the top counted, so "lid on the pot" passed with the lid lying
    inside the pot, and "on the table" passed anywhere within 8 cm of it."""
    p, known = _pos(state, object), _aabb(state, object) is not None
    if p is None:
        return None
    if support == "table":
        z = state.get("support_z")
        if z is None:
            return None
        return bool(abs(_bottom(state, object) - z) < REST_TOL_M) if known else bool(abs(p[2] - z) < 0.08)
    box = _aabb(state, support)
    if box is None:
        return None
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
    over = bool(np.all(p[:2] >= lo[:2] - margin_m) and np.all(p[:2] <= hi[:2] + margin_m))
    return bool(over and (abs(_bottom(state, object) - hi[2]) < REST_TOL_M if known else p[2] >= hi[2] - 0.03))


def p_displaced(state, object, min_m=0.05, direction=None, _start=None):
    p = _pos(state, object)
    if p is None or _start is None:
        return None
    return bool(np.linalg.norm(np.asarray(p)[:2] - np.asarray(_start)[:2]) >= min_m)


def p_dropped_off_table(state, object):
    p = _pos(state, object)
    if p is None or state.get("support_z") is None:
        return None
    return bool(p[2] < state["support_z"] - 0.05)


PREDICATES = dict(distance_lt=p_distance_lt, grasped=p_grasped, not_grasped=p_not_grasped,
                  height_above_support_gt=p_height_above_support_gt, inside=p_inside, on_top=p_on_top,
                  displaced=p_displaced, dropped_off_table=p_dropped_off_table)


def evaluate_predicate(spec, state, context):
    (name, args), = spec.items()
    if name == "timeout_s":
        return bool(state["t"] - context["t0"] > args)
    if name == "all":
        values = [evaluate_predicate(s, state, context) for s in args]
        return None if any(v is None for v in values) else all(values)
    fn = PREDICATES[name]
    args = dict(args)
    if name == "displaced":
        args["_start"] = context.get("start_pos", {}).get(args["object"])
    return fn(state, **args)


@dataclass
class Trace:
    stage: list = field(default_factory=list)
    reward: list = field(default_factory=list)
    success: list = field(default_factory=list)
    failure: list = field(default_factory=list)
    events: list = field(default_factory=list)
    undecided_steps: int = 0

    def summary(self):
        return dict(stages_reached=max(self.stage) if self.stage else 0, total_reward=float(sum(self.reward)),
                    success=bool(any(self.success)), failure=bool(any(self.failure)), events=self.events,
                    undecided_steps=self.undecided_steps, steps=len(self.stage))


class StepHarness:
    """Evaluates one compiled task step over a state stream."""

    def __init__(self, step, dense=False, contact_shaping=0.0, demo_object_path=None, path_shaping=0.0):
        """contact_shaping: per-update weight of the sustained-contact reward (DemoMimic, arXiv 2609.01938: reward grows
        quadratically with the contact streak while the demo says the object should be held; removing it drove real
        drop rates towards 100 %). demo_object_path(t) -> xyz: the demonstrated object path; path_shaping: weight of the
        object-centric tracking penalty while carrying (PhysWorld, arXiv 2511.07416: object motion, not robot motion).
        Both are shaping only: success and failure are unchanged."""
        self.step, self.dense = step, dense
        self.contact_shaping, self.demo_object_path, self.path_shaping = contact_shaping, demo_object_path, path_shaping
        self.stage_index, self.success_since, self.context = 0, None, {}
        self.drop_since = None
        self.held_this_close = False
        self.stage_since = None
        self.contact_since = None
        names = [st["name"] for st in step["stages"]]
        self._grasp_i = names.index("grasp") if "grasp" in names else None
        self._release_i = names.index("release") if "release" in names else len(names)
        self.trace = Trace()

    DROP_S = 0.3  # contact lost this long while still commanded closed = dropped (not a one-frame contact flicker)

    def _dropped(self, state):
        """Built-in failure: after the grasp stage and before the release stage, the object is lost while the gripper is
        still commanded closed, continuously for DROP_S."""
        if self._grasp_i is None or not (self._grasp_i < self.stage_index <= self._release_i):
            self.drop_since = None
            self.held_this_close = False
            return False
        held = p_grasped(state, self.step["stages"][self._grasp_i]["predicate"]["grasped"]["object"])
        closed = state.get("gripper", {}).get("closed_cmd") is True
        # only what was held under THIS close command can be dropped: after a re-grasp (opened, told to close again)
        # the fingers are still travelling and have lost nothing
        self.held_this_close = closed and (self.held_this_close or held is True)
        if held is False and closed and self.held_this_close:
            self.drop_since = state["t"] if self.drop_since is None else self.drop_since
            return state["t"] - self.drop_since >= self.DROP_S
        self.drop_since = None
        return False

    CONTACT_STREAK_S = 1.0  # the sustained-contact reward saturates after this long a streak

    def _carry_shaping(self, state):
        """Shaping inside the carry window (grasp fired, release not yet): sustained contact (quadratic in the streak,
        saturating at CONTACT_STREAK_S) and object-path tracking. Zero outside the window and when weights are 0."""
        carrying = self._grasp_i is not None and self._grasp_i < self.stage_index <= self._release_i
        if not carrying:
            self.contact_since = None
            return 0.0
        r = 0.0
        obj = self.step["stages"][self._grasp_i]["predicate"]["grasped"]["object"]
        if self.contact_shaping:
            if p_grasped(state, obj) is True:
                self.contact_since = state["t"] if self.contact_since is None else self.contact_since
                streak = min((state["t"] - self.contact_since) / self.CONTACT_STREAK_S, 1.0)
                r += self.contact_shaping * streak ** 2
            else:
                self.contact_since = None
        if self.path_shaping and self.demo_object_path is not None:
            p, target = _pos(state, obj), self.demo_object_path(state["t"])
            if p is not None and target is not None:
                r -= self.path_shaping * float(np.linalg.norm(np.asarray(p) - np.asarray(target)))
        return r

    def update(self, state):
        if not self.context:
            self.context = dict(t0=state["t"], start_pos={n: o.get("pos") for n, o in state["objects"].items()})
        reward, undecided = 0.0, False
        stages = self.step["stages"]
        while self.stage_index < len(stages):
            value = evaluate_predicate(stages[self.stage_index]["predicate"], state, self.context)
            if value is None:
                undecided = True
                break
            if not value:
                self.stage_since = None
                break
            hold = stages[self.stage_index].get("hold_s", 0)
            if hold:  # e.g. lift-and-hold: the predicate must stay true for hold_s before the stage fires
                self.stage_since = state["t"] if self.stage_since is None else self.stage_since
                if state["t"] - self.stage_since < hold:
                    break
                self.stage_since = None
            reward += stages[self.stage_index]["reward"]
            self.trace.events.append(dict(stage=stages[self.stage_index]["name"], t=round(state["t"], 3)))
            self.stage_index += 1
        if self.dense and self.stage_index < len(stages):
            pred = stages[self.stage_index]["predicate"]
            if "distance_lt" in pred:
                a, b = pred["distance_lt"]["a"], pred["distance_lt"]["b"]
                pa, pb = _pos(state, a), _pos(state, b)
                if pa is not None and pb is not None:
                    reward -= 0.01 * float(np.linalg.norm(np.asarray(pa) - np.asarray(pb)))
        reward += self._carry_shaping(state)
        ok = evaluate_predicate({"all": self.step["success"]["all"]}, state, self.context) if "all" in self.step["success"] else None
        # Success requires the whole stage sequence: otherwise a task whose goal already holds at the start
        # ("put the toy on the table" with the toy on the table) is "solved" by doing nothing (reward hacking).
        if self.stage_index < len(stages):
            ok = False
        if ok:
            self.success_since = state["t"] if self.success_since is None else self.success_since
        else:
            self.success_since = None
        success = bool(self.success_since is not None and state["t"] - self.success_since >= self.step["success"].get("hold_s", 0))
        failure = any(evaluate_predicate(f, state, self.context) for f in self.step.get("failure", [])) or self._dropped(state)
        self.trace.undecided_steps += int(undecided)
        self.trace.stage.append(self.stage_index)
        self.trace.reward.append(reward)
        self.trace.success.append(success)
        self.trace.failure.append(bool(failure))
        return reward, success, failure
