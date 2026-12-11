"""Apply a test case's recorded settings inside the team's MuJoCo scene, then run the scripted controller, a reference
controller under the case's own conditions, and the policies. The scene compiler, robot, closed loop and success
checks are the team's own code, unchanged; this module only changes model numbers before a run and wraps what the
policy reads and commands during it.

With every setting at its normal value nothing is changed and nothing is wrapped, so a policy's run is the team's own.

Settings (the `sim` object of a scenes line; anything left out is normal):
  friction_table_scale, friction_finger_scale   multiply the sliding friction of the object on the table and in the fingers
  object_mass_scale, grip_force_scale           multiply the object's mass and the gripper's force limit
  obs_noise_m                                   random error on the object position the policy reads, each frame
  obs_bias_m, obs_bias_deg                      a constant offset of that size and table-plane direction on that reading
  obs_dropout                                   chance per frame that the reading is the previous one
  obs_delay_frames                              the reading is this many frames old
  action_noise_m                                random error on the commanded fingertip position
  action_delay_frames                           commands take effect this many frames late (the hand holds still at first)
  calibration_offset_m, calibration_deg         camera-to-robot calibration error: the object and the target are both read
                                                shifted by that much in that direction, so the hand aims beside them
  nudge_slide_m, nudge_deg, nudge_frame         at that frame the object is knocked so that it slides about that far
  seed                                          seed of the random errors
  horizon_factor                                diagnostic only: the policy's time limit as a multiple of the scripted
                                                episode's frames (0 keeps the team's own value)

A row holds three kinds of result:
  scripted    the team's scripted controller with perfect information, in the case's world (friction, mass, grip force)
  reference   the same controller under the case's own conditions, as a careful controller could meet them: it is told
              the wrong positions the policy is told (a constant offset and a calibration error as they are; random
              error averaged over one second of readings), its commands carry the same random error, and after a knock
              it looks again (the scene is rebuilt where the knock leaves the object). Stale or late readings of an
              object that does not move, and late commands of a timed plan, do not change it. None when the knock
              leaves the object tilted, moving or off the table.
  policy      each policy within the team's time limit; a policy that fails is run once more with MORE_TIME times the
              limit, and `more_time` says whether it then succeeds and `frames_needed` when it first had the task done.
"""
import collections
import contextlib
import dataclasses
import math
from pathlib import Path

import numpy as np

NORMAL = dict(friction_table_scale=1.0, friction_finger_scale=1.0, object_mass_scale=1.0, grip_force_scale=1.0, obs_noise_m=0.0, obs_bias_m=0.0, obs_bias_deg=0.0,
              obs_dropout=0.0, obs_delay_frames=0, action_noise_m=0.0, action_delay_frames=0, calibration_offset_m=0.0, calibration_deg=0.0,
              nudge_slide_m=0.0, nudge_deg=0.0, nudge_frame=6, seed=0, horizon_factor=0.0)
GRIPPER_ACTUATOR = 7
GRAVITY = 9.81
MORE_TIME = 3.0                  # the time limit of the second run of a policy that failed, in scripted episodes
READINGS_AVERAGED = 15           # the reference averages this many readings (one second) before it plans
UPRIGHT = 0.97                   # a face counts as flat on the table when its axis is this close to vertical
SETTLE_AFTER_KNOCK_S = 4.0


def settings(sim):
    unknown = set(sim or {}) - set(NORMAL)
    if unknown:
        raise ValueError(f"unknown settings: {sorted(unknown)}")
    return {**NORMAL, **(sim or {})}


def contact_friction(model, object_geoms, other_geoms):
    """The sliding friction MuJoCo uses between the object and those geoms: the larger of the two (equal priorities)."""
    return max(float(model.geom_friction[g][0]) for g in object_geoms), max((float(model.geom_friction[g][0]) for g in other_geoms), default=0.0)


def apply_physics(model, s):
    """Change model numbers for friction, mass and grip force. Returns what was done; does nothing at normal values."""
    from scenespec.compile import OBJECT_BODY, TABLE_GEOM, TARGET_BODY      # noqa: PLC0415

    obj, dest = model.body(OBJECT_BODY).id, model.body(TARGET_BODY).id
    object_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == obj]
    support_geoms = [model.geom(TABLE_GEOM).id] + [g for g in range(model.ngeom) if model.geom_bodyid[g] == dest]
    pad_geoms = [g for g in range(model.ngeom) if "pad" in model.geom(g).name and model.body(model.geom_bodyid[g]).name.startswith("g_")]
    table_now = max(*contact_friction(model, object_geoms, [model.geom(TABLE_GEOM).id]))
    finger_now = max(*contact_friction(model, object_geoms, pad_geoms))
    done = dict(pad_geoms=len(pad_geoms), table_friction_normal=round(table_now, 4), finger_friction_normal=round(finger_now, 4))
    if s["friction_table_scale"] != 1.0 or s["friction_finger_scale"] != 1.0:
        table, finger = table_now * s["friction_table_scale"], finger_now * s["friction_finger_scale"]
        for g in object_geoms:          # the contact takes the larger of the two geoms, so the object must not exceed either target
            model.geom_friction[g][0] = min(table, finger)
        for g in support_geoms:
            model.geom_friction[g][0] = table
        for g in pad_geoms:
            model.geom_friction[g][0] = finger
        done.update(table_friction=round(table, 4), finger_friction=round(finger, 4))
    if s["object_mass_scale"] != 1.0:
        model.body_mass[obj] *= s["object_mass_scale"]
        model.body_inertia[obj] *= s["object_mass_scale"]
        import mujoco      # noqa: PLC0415

        mujoco.mj_setConst(model, mujoco.MjData(model))          # recompute the constants MuJoCo derives from the masses
        done["object_mass_kg"] = round(float(model.body_mass[obj]), 5)
    if s["grip_force_scale"] != 1.0:
        if not model.actuator_forcelimited[GRIPPER_ACTUATOR]:
            raise RuntimeError("the gripper actuator has no force limit to scale")
        model.actuator_forcerange[GRIPPER_ACTUATOR] *= s["grip_force_scale"]
        done["grip_force_range"] = [round(float(v), 4) for v in model.actuator_forcerange[GRIPPER_ACTUATOR]]
    done["table_friction_effective"] = round(table_now * s["friction_table_scale"], 4)
    return done


class Perturbed:
    """A policy whose readings of the object and whose commands carry the case's errors."""

    def __init__(self, policy, s, rng):
        self.policy, self.s, self.rng = policy, s, rng
        self.bias = s["obs_bias_m"] * np.array([math.cos(math.radians(s["obs_bias_deg"])), math.sin(math.radians(s["obs_bias_deg"])), 0.0])
        self.shift = s["calibration_offset_m"] * np.array([math.cos(math.radians(s["calibration_deg"])), math.sin(math.radians(s["calibration_deg"])), 0.0])
        self.seen, self.reported, self.commands = collections.deque(maxlen=64), None, collections.deque(maxlen=64)
        self.reads = any(s[k] for k in ("obs_noise_m", "obs_bias_m", "obs_dropout", "obs_delay_frames", "calibration_offset_m"))
        self.acts = any(s[k] for k in ("action_noise_m", "action_delay_frames"))

    def __call__(self, state):
        s = self.s
        if self.reads:
            state = np.array(state, dtype=np.float32)
            self.seen.append(state[6:9].copy())
            delay = int(s["obs_delay_frames"])
            fresh = self.seen[max(0, len(self.seen) - 1 - delay)]
            if self.reported is not None and s["obs_dropout"] > 0 and self.rng.random() < s["obs_dropout"]:
                reading = self.reported          # a stale reading: the last one reported
            else:
                reading = fresh + self.bias + (self.rng.normal(0.0, s["obs_noise_m"], 3) if s["obs_noise_m"] > 0 else 0.0)
            self.reported = np.asarray(reading, dtype=np.float32)
            state[6:9] = self.reported + self.shift          # the calibration error moves the object and the target together
            state[15:17] = state[15:17] + self.shift[:2]
            state[21:24] = state[6:9] - state[0:3]          # the state's own "object minus fingertip" entry
        action = np.asarray(self.policy(state), dtype=float)
        if not self.acts:
            return action
        action = action.copy()
        if s["action_noise_m"] > 0:
            action[:3] += self.rng.normal(0.0, s["action_noise_m"], 3)
        delay = int(s["action_delay_frames"])
        if delay:
            self.commands.append(action)
            if len(self.commands) <= delay:          # nothing has arrived yet: hold the hand where it is, open
                return np.array([state[0], state[1], state[2], state[3], state[4], 0.0], dtype=float)
            return self.commands[-1 - delay]
        return action


class Nudge:
    """Knock the object once, at one control frame, so that it slides about the stated distance."""

    def __init__(self, s, table_friction):
        self.s, self.frame, self.speed = s, 0, math.sqrt(2.0 * table_friction * GRAVITY * s["nudge_slide_m"])

    def __call__(self, model, data):
        from scenespec.compile import OBJECT_BODY      # noqa: PLC0415

        self.frame += 1
        if self.frame == int(self.s["nudge_frame"]):
            adr = int(model.body_dofadr[model.body(OBJECT_BODY).id])
            data.qvel[adr] += self.speed * math.cos(math.radians(self.s["nudge_deg"]))
            data.qvel[adr + 1] += self.speed * math.sin(math.radians(self.s["nudge_deg"]))


class Watch:
    """The first control frame at which the task's end conditions all hold (goal reached, object released and at rest).
    `also` is another per-frame callable to run first (the knock)."""

    def __init__(self, relation, also=None):
        self.relation, self.also, self.frame, self.done_at = relation, also, 0, None

    def __call__(self, model, data):
        from scenespec.compile import OBJECT_BODY, TARGET_BODY, goal_reached      # noqa: PLC0415
        from scenespec.controller import REST_SPEED_M_S      # noqa: PLC0415

        if self.also is not None:
            self.also(model, data)
        self.frame += 1
        if self.done_at is not None or goal_reached(model, data, self.relation) is not True:
            return
        obj = model.body(OBJECT_BODY).id
        if float(np.linalg.norm(data.cvel[obj][3:])) > REST_SPEED_M_S:
            return
        others = (0, obj, model.body(TARGET_BODY).id)
        for c in data.contact[: data.ncon]:
            pair = (int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2]))
            if obj in pair and any(b not in others for b in pair):
                return          # the robot still touches the object
        self.done_at = self.frame


def told_spec(spec, s):
    """The scene as a careful controller would be told it under the case's reading errors: the object shifted by the
    constant offset, by the calibration error and by the mean of one second of the random error; the target shifted
    by the calibration error."""
    unit = lambda degrees: np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])  # noqa: E731
    shift = s["calibration_offset_m"] * unit(s["calibration_deg"])
    noise = np.random.default_rng([int(s["seed"]), 99]).normal(0.0, s["obs_noise_m"], (READINGS_AVERAGED, 2)).mean(axis=0) if s["obs_noise_m"] > 0 else 0.0
    obj = np.array(spec.object.xy_m) + s["obs_bias_m"] * unit(s["obs_bias_deg"]) + shift + noise
    target = np.array(spec.target.xy_m) + shift
    return dataclasses.replace(spec, object=dataclasses.replace(spec.object, xy_m=(float(obj[0]), float(obj[1]))),
                               target=dataclasses.replace(spec.target, xy_m=(float(target[0]), float(target[1]))))


def knock_outcome(model, spec, s, table_friction):
    """Where the knock leaves the object with the arm parked: (facts, the scene's spec after the knock or None when the
    object does not end flat on the table). A fallen object's extents are re-read with its longer side as the length,
    so the gripper would close across the shorter one."""
    import mujoco      # noqa: PLC0415
    from scenespec.compile import OBJECT_BODY, TABLE_TOP_M      # noqa: PLC0415
    from scenespec.controller import FPS, REST_SPEED_M_S      # noqa: PLC0415
    from scenespec.simcheck import HOME_Q      # noqa: PLC0415

    data = mujoco.MjData(model)
    data.qpos[:7] = HOME_Q
    data.ctrl[:7] = HOME_Q
    mujoco.mj_forward(model, data)
    body, nudge = model.body(OBJECT_BODY).id, Nudge(s, table_friction)
    start = data.xpos[body].copy()
    for _ in range(int(s["nudge_frame"]) + round(SETTLE_AFTER_KNOCK_S * FPS)):
        for _ in range(round(1.0 / FPS / model.opt.timestep)):
            mujoco.mj_step(model, data)
        nudge(model, data)
    rot, pos, size = data.xmat[body].reshape(3, 3).copy(), data.xpos[body].copy(), spec.object.size_m
    up = int(np.argmax(np.abs(rot[2])))          # the object's own axis that now points up
    facts = dict(moved_m=round(float(np.linalg.norm(pos[:2] - start[:2])), 4), fell_over=up != 2, upright=round(float(abs(rot[2, up])), 3))
    flat = abs(rot[2, up]) >= UPRIGHT and float(np.linalg.norm(data.cvel[body][3:])) <= REST_SPEED_M_S and abs(pos[2] - (TABLE_TOP_M + size[up] / 2)) <= 0.015
    if not flat:
        return dict(facts, rests="tilted, moving or off the table"), None
    a, b = (k for k in range(3) if k != up)
    length, width = (0, 1) if up == 2 else ((a, b) if size[a] >= size[b] else (b, a))
    yaw = (math.atan2(rot[1, length], rot[0, length]) + math.pi / 2) % math.pi - math.pi / 2          # the box is the same half a turn round
    after = dataclasses.replace(spec, object=dataclasses.replace(spec.object, size_m=(size[length], size[width], size[up]),
                                                                 xy_m=(float(pos[0]), float(pos[1])), yaw_rad=float(yaw)))
    return dict(facts, rests="flat on the table"), after


@contextlib.contextmanager
def command_noise(s):
    """While open, the scripted controller's commanded fingertip positions carry the case's random command error."""
    from scenespec import controller      # noqa: PLC0415

    if s["action_noise_m"] <= 0:
        yield
        return
    original, rng = controller.plan, np.random.default_rng([int(s["seed"]), 98])

    def plan(spec, relation):
        positions, grip, marks = original(spec, relation)
        noise = rng.normal(0.0, s["action_noise_m"], positions.shape)
        noise[0] = 0.0          # the start pose is where the arm already is
        return positions + noise, grip, marks

    controller.plan = plan
    try:
        yield
    finally:
        controller.plan = original


def reference_run(model, spec, relation, s, done, menagerie, scripted):
    """The scripted controller under the case's own conditions (see the module docstring). Returns row fields."""
    from scenespec.compile import build_scene      # noqa: PLC0415
    from scenespec.controller import run_controller      # noqa: PLC0415
    from scenespec.simcheck import check_model      # noqa: PLC0415

    out, world, true = {}, model, spec
    if s["nudge_slide_m"] > 0:
        out["knock"], after = knock_outcome(model, spec, s, done["table_friction_effective"])
        if after is None:
            return dict(out, reference=None, reference_note=out["knock"]["rests"])
        try:
            world = build_scene(after, Path(menagerie))
            apply_physics(world, s)
            settle, _ = check_model(world, relation)
        except Exception as error:  # noqa: BLE001 - a scene the compiler refuses is a scene nobody can run
            return dict(out, reference=False, reference_note=f"the scene after the knock does not build ({type(error).__name__})")
        if not all(settle.values()):
            return dict(out, reference=None, reference_note="the scene after the knock does not settle: " + ", ".join(k for k, v in settle.items() if not v))
        true = after
    reads = bool(s["obs_bias_m"] or s["calibration_offset_m"] or s["obs_noise_m"])
    if world is model and not reads and s["action_noise_m"] <= 0:
        return dict(out, reference=scripted, reference_note="same as the scripted run")
    told = told_spec(true, s) if reads else true
    with command_noise(s):
        checks, _ = run_controller(world, told, relation)
    return dict(out, reference=all(checks.values()), reference_failed=[k for k, v in checks.items() if not v],
                told_offset_m=round(math.hypot(told.object.xy_m[0] - true.object.xy_m[0], told.object.xy_m[1] - true.object.xy_m[1]), 4))


def run_scene(job):
    """One scene: settle check, scripted controller, reference controller, then every policy with all the settings."""
    import warnings      # noqa: PLC0415

    warnings.filterwarnings("ignore")
    from scenespec.compile import build_scene      # noqa: PLC0415
    from scenespec.controller import plan, run_controller      # noqa: PLC0415
    from scenespec.policy import env as policy_env      # noqa: PLC0415
    from scenespec.policy.env import Mlp, run_policy      # noqa: PLC0415
    from scenespec.simcheck import check_model      # noqa: PLC0415
    from scenespec.spec import parse_spec      # noqa: PLC0415

    s = settings(job.get("sim"))
    team_horizon = policy_env.__dict__.setdefault("TEAM_HORIZON_FACTOR", policy_env.HORIZON_FACTOR)
    first_limit = s["horizon_factor"] or team_horizon
    spec, relation = parse_spec(job["spec"]), job["relation"]
    model = build_scene(spec, Path(job["menagerie"]))
    done = apply_physics(model, s)
    settle, _ = check_model(model, relation)
    row = dict(id=job["id"], stage3=all(settle.values()), stage3_failed=[k for k, v in settle.items() if not v], applied=done, policy={}, failed={})
    if not row["stage3"]:
        return row
    checks, _ = run_controller(model, spec, relation)
    row["scripted"], row["scripted_failed"] = all(checks.values()), [k for k, v in checks.items() if not v]
    if job.get("reference", True):
        row.update(reference_run(model, spec, relation, s, done, job["menagerie"], row["scripted"]))
    row["frames_scripted"] = len(plan(spec, relation)[0])
    for index, path in enumerate(job["weights"]):
        policy, name = Mlp(dict(np.load(path))), Path(path).stem

        def attempt(limit, watch):
            wrapped = Perturbed(policy, s, np.random.default_rng([int(s["seed"]), index]))
            act = wrapped if (wrapped.reads or wrapped.acts) else policy
            nudge = Nudge(s, done["table_friction_effective"]) if s["nudge_slide_m"] > 0 else None
            observer = Watch(relation, also=nudge) if watch else nudge
            policy_env.HORIZON_FACTOR = limit          # set on every run: a worker process is reused
            try:
                result, extra = run_policy(model, spec, relation, act, on_frame=observer)
            finally:
                policy_env.HORIZON_FACTOR = team_horizon
            return result, extra, observer

        checks, extra, _ = attempt(first_limit, watch=False)
        row["policy"][name], row["failed"][name] = all(checks.values()), [k for k, v in checks.items() if not v]
        row.setdefault("end_xyz", {})[name] = extra.get("end_xyz")
        if not row["policy"][name] and job.get("more_time", True) and checks.get("path_reachable", True):
            checks, _, watch = attempt(MORE_TIME, watch=True)
            row.setdefault("more_time", {})[name] = all(checks.values())
            row.setdefault("frames_needed", {})[name] = watch.done_at
    return row
