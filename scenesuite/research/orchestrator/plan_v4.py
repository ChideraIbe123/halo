"""Orchestrator, plan format 4: a test plan organised around what goes wrong with a task in the real world.

Each factor names a real-world failure source and how it shows up for a policy that reads numbers, and it either SETS
settings (scene parameters as in format 3, simulator settings recorded for the runner, or the object itself through
`object_variant`), or names a MEASURE over scene quantities (format 3's safe evaluator, imported). Six families must
each be covered or listed as not applicable with a reason.

The simulator setting names below are a contract with the simulator runner: do not rename them. "scale" settings
multiply the simulator's normal value (normal 1.0); "error" and "nudge" settings are offsets (normal 0).
calibration_offset_m follows the runner's contract as revised after the v4 plans were asked for: a camera-to-robot
calibration error that shifts the object and target the policy reads (the plans were written under the older wording,
"the hand goes to an offset point"; levels in metres stay valid and were not re-asked).

    cd sim-probes && OPENAI_API_KEY=... python3 orchestrator/plan_v4.py          # ask astra for both plans

Writes orchestrator/results/plan_v4_<task>.json. The key is read from the environment and never printed.
"""
import itertools
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import library_v4 as LIB  # noqa: E402
import plan_v3 as P3  # noqa: E402  (puts the team's package on sys.path)
from plan_v3 import (BASIC, CONST, DERIVED, MAX_LEVELS, MIN_LEVELS, TASKS, X_M, Y_M, ExprError, _num,  # noqa: E402,F401
                     compile_expr, load_sizes, load_task, quantities, read_plan, size_room)
from scenespec import spec as S  # noqa: E402

CACHE, LEDGER, CAP = HERE / "cache", HERE / "results" / "ledger_v4.json", 4.0
FPS = 15

# ---------------------------------------------------------------------------------------------- settings a factor may set
# role: scale (multiplier, normal 1.0), error (offset size, normal 0), nudge (normal 0), direction / frame (drawn by
# code when the plan gives only the size), scene (format 3 geometry parameter), cat (categorical), variant.
SIM = {
    "obs_noise_m": dict(role="error", limits=(0.0, 0.05), family="sees_badly",
                        doc="random error in metres on the object position the policy reads, drawn afresh every frame"),
    "obs_bias_m": dict(role="error", limits=(0.0, 0.10), family="sees_badly", pair=("obs_bias_deg",),
                       doc="a constant offset of this size in metres on the object position the policy reads (code draws its table-plane direction obs_bias_deg)"),
    "obs_bias_deg": dict(role="direction", limits=(-180.0, 180.0), family="sees_badly", size="obs_bias_m",
                         doc="direction of obs_bias_m in the table plane, degrees (0 = +x away from the robot, 90 = +y to its left); drawn uniformly by code unless set"),
    "obs_dropout": dict(role="error", limits=(0.0, 0.95), family="sees_badly",
                        doc="chance per frame, 0 to 1, that the reading is stale (the policy gets the previous frame's position again)"),
    "obs_delay_frames": dict(role="error", limits=(0, 30), integer=True, family="sees_badly",
                             doc=f"whole frames of lag on the object reading (the policy runs at {FPS} frames a second)"),
    "friction_table_scale": dict(role="scale", limits=(0.02, 3.0), family="world_differs", doc="multiplier on the friction between object and table"),
    "friction_finger_scale": dict(role="scale", limits=(0.02, 3.0), family="world_differs", doc="multiplier on the friction between object and fingers"),
    "object_mass_scale": dict(role="scale", limits=(0.1, 10.0), family="world_differs", doc="multiplier on the object mass the simulator derives from its volume"),
    "grip_force_scale": dict(role="scale", limits=(0.05, 3.0), family="robot_off", doc="multiplier on the gripper's closing force"),
    "action_noise_m": dict(role="error", limits=(0.0, 0.03), family="robot_off", doc="random error in metres on the commanded fingertip position, drawn afresh every frame"),
    "action_delay_frames": dict(role="error", limits=(0, 30), integer=True, family="robot_off", doc="whole frames of lag between a command and its execution"),
    "calibration_offset_m": dict(role="error", limits=(0.0, 0.05), family="robot_off", pair=("calibration_deg",),
                                 doc="camera-to-robot calibration error: the policy reads both the object and the target shifted by this many metres in direction calibration_deg (drawn by code), so the hand aims beside them; commands are not shifted"),
    "calibration_deg": dict(role="direction", limits=(-180.0, 180.0), family="robot_off", size="calibration_offset_m",
                            doc="direction of calibration_offset_m in the table plane, degrees; drawn uniformly by code unless set"),
    "nudge_slide_m": dict(role="nudge", limits=(0.0, 0.25), family="changes_mid_task", pair=("nudge_deg", "nudge_frame"),
                          doc="the object is knocked so that it slides about this many metres before the pickup (0 is none; code draws the direction nudge_deg and the frame nudge_frame)"),
    "nudge_deg": dict(role="direction", limits=(-180.0, 180.0), family="changes_mid_task", size="nudge_slide_m",
                      doc="direction of the nudge in the table plane, degrees; drawn uniformly by code unless set"),
    "nudge_frame": dict(role="frame", limits=(3, 12), integer=True, family="changes_mid_task", size="nudge_slide_m",
                        doc="frame at which the nudge happens, a whole number from 3 to 12, before the pickup; drawn uniformly by code unless set"),
}
SCENE = {k: dict(P3.PARAMS[k], role="cat" if P3.PARAMS[k]["kind"] == "cat" else ("scale" if k.endswith("_scale") else "scene"), family="scene_unexpected")
         for k in ("object_yaw_deg", "object_size_scale", "object_length_scale", "target_size_scale", "target_height_scale", "object_stance")}
VARIANT = "object_variant"
SETTINGS = {**SCENE, **SIM, VARIANT: dict(role="variant", family="object_differs",
                                          doc="the object itself is replaced: a level is a list of other object names from the list below; code picks one per case and uses the size the language model wrote for it")}
NORMAL = {"scale": 1.0, "error": 0.0, "nudge": 0.0}
SIM_NAMES = frozenset(SIM)
DRAWN = {"direction": (-180.0, 180.0), "frame": (3, 12)}

FAMILIES = {
    "sees_badly": "the robot sees badly (dark room, glare, something in front of the camera, a bumped camera)",
    "world_differs": "the world behaves differently (a slippery or sticky table, worn or dusty finger pads, a heavier or lighter object)",
    "robot_off": "the robot itself is off (weak grip, jittery or laggy control, a calibration error)",
    "changes_mid_task": "things change mid-task (someone or something bumps the object before the pickup)",
    "scene_unexpected": "the scene is not as expected (where things stand, how the object is turned or lies, sizes, fit, reach)",
    "object_differs": "the object itself is different (another object that could be used in this task in place of the original)",
}
FAMILY_IDS = tuple(FAMILIES) + ("task_specific",)
MEASURE_FAMILIES = ("scene_unexpected", "task_specific")
STANCES = ("as_written", "on_end", "flat")


# ---------------------------------------------------------------------------------------------- validator
def _set_names(f):
    s = f.get("sets")
    return [s] if isinstance(s, str) else s


def level_ranges(f, level):
    """{setting: (low, high)} for a numeric level of a sets-factor (single form low/high, list form ranges)."""
    names = _set_names(f)
    if isinstance(f.get("sets"), str):
        return {names[0]: (level.get("low"), level.get("high"))}
    rs = level.get("ranges") or {}
    return {n: tuple(rs.get(n) or (None, None)) if isinstance(rs.get(n), (list, tuple)) and len(rs.get(n)) == 2 else (None, None) for n in names}


def validate(plan, offered=None, original=None, context=None):
    """(errors, compiled, warnings). errors empty means accepted; compiled maps a measure factor's name to its function.
    `offered` is the list of object names the prompt gave and `original` the task's object name; `context` =
    dict(base=..., library=..., sizes=..., contract=...) switches on the check that every listed variant can meet the
    default level of every measure over sizes alone."""
    errors, warnings, compiled = [], [], {}
    if not isinstance(plan, dict) or not isinstance(plan.get("factors"), list) or not plan["factors"]:
        return ["the answer has no non-empty \"factors\" list"], compiled, warnings
    offered = set(offered or ())
    names, setters, covered = set(), {}, set()
    for i, f in enumerate(plan["factors"]):
        where = f"factor {i}"
        if not isinstance(f, dict):
            errors.append(f"{where}: not an object")
            continue
        name = f.get("name")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{where}: missing name")
            continue
        where = f"factor {name!r}"
        if name in names:
            errors.append(f"{where}: duplicate name")
        names.add(name)
        family = f.get("family")
        if family not in FAMILY_IDS:
            errors.append(f"{where}: family must be one of {list(FAMILY_IDS)}")
        for key in ("real_world_cause", "how_it_shows"):
            if not isinstance(f.get(key), str) or not f[key].strip():
                errors.append(f"{where}: needs a non-empty \"{key}\"")
        has_set, has_measure = f.get("sets") is not None, f.get("measure") is not None
        if has_set == has_measure:
            errors.append(f"{where}: give exactly one of \"sets\" and \"measure\"" + (" (it has both)" if has_set else " (it has neither)"))
            continue
        levels = f.get("levels")
        if not isinstance(levels, list) or not MIN_LEVELS <= len(levels) <= MAX_LEVELS:
            errors.append(f"{where}: needs {MIN_LEVELS} to {MAX_LEVELS} levels")
            continue
        d = f.get("default_level")
        if isinstance(d, bool) or not isinstance(d, int) or not 0 <= d < len(levels):
            errors.append(f"{where}: default_level {d!r} is not an index into its {len(levels)} levels")
            d = None
        if family in FAMILY_IDS:
            covered.add(family)
        if has_measure:
            if family not in MEASURE_FAMILIES:
                errors.append(f"{where}: a measure belongs to family scene_unexpected or task_specific")
            try:
                compiled[name] = compile_expr(f["measure"])[0]
            except ExprError as error:
                errors.append(f"{where}: measure {f['measure']!r} rejected: {error}")
            for k, level in enumerate(levels):
                if not isinstance(level, dict) or not isinstance(level.get("label"), str):
                    errors.append(f"{where} level {k}: needs an object with a label")
                elif not (_num(level.get("low")) and _num(level.get("high"))):
                    errors.append(f"{where} level {k}: needs numeric \"low\" and \"high\"")
                elif level["low"] >= level["high"]:
                    errors.append(f"{where} level {k}: low {level['low']} must be below high {level['high']}")
            continue
        sets = _set_names(f)
        if not isinstance(sets, list) or not sets or not all(isinstance(s, str) for s in sets) or len(set(sets)) != len(sets):
            errors.append(f"{where}: \"sets\" must be a setting name or a list of distinct setting names")
            continue
        unknown = [s for s in sets if s not in SETTINGS]
        if unknown:
            errors.append(f"{where}: sets unknown setting(s) {unknown}; allowed names are {list(SETTINGS)}")
            continue
        for s in sets:
            if s in setters:
                errors.append(f"{where}: setting {s!r} is already set by factor {setters[s]!r}")
            setters[s] = name
            if family not in ("task_specific", None) and family in FAMILY_IDS and SETTINGS[s]["family"] != family:
                errors.append(f"{where}: setting {s!r} belongs to family {SETTINGS[s]['family']!r}, not {family!r} (or use task_specific)")
            if SETTINGS[s]["role"] in DRAWN and SETTINGS[s]["size"] not in sets:
                errors.append(f"{where}: {s!r} may only be set together with its size setting {SETTINGS[s]['size']!r} in the same factor")
        special = [s for s in sets if SETTINGS[s]["role"] in ("variant", "cat")]
        if special and len(sets) > 1:
            errors.append(f"{where}: {special[0]!r} must be the only setting of its factor")
            continue
        if sets == [VARIANT]:
            seen = {}
            for k, level in enumerate(levels):
                lw = f"{where} level {k}"
                objs = level.get("objects") if isinstance(level, dict) else None
                if not isinstance(level, dict) or not isinstance(level.get("label"), str) or not isinstance(objs, list) or not objs or not all(isinstance(o, str) for o in objs):
                    errors.append(f"{lw}: needs a label and \"objects\", a non-empty list of object names")
                    continue
                bad = [o for o in objs if o not in offered]
                if bad:
                    errors.append(f"{lw}: object name(s) {bad} are not in the list of objects given")
                for o in objs:
                    if o in seen and seen[o] != k:
                        errors.append(f"{lw}: object {o!r} is already in level {seen[o]}")
                    seen[o] = k
                if k == d and objs != [original]:
                    errors.append(f"{lw}: the default level of object_variant must be exactly [{original!r}], the original object")
                if k != d and original in objs:
                    errors.append(f"{lw}: the original object {original!r} belongs only in the default level")
            continue
        if sets == ["object_stance"]:
            for k, level in enumerate(levels):
                values = level.get("values") if isinstance(level, dict) else None
                if not isinstance(level, dict) or not isinstance(level.get("label"), str) or not isinstance(values, list) or not values or any(v not in STANCES for v in values):
                    errors.append(f"{where} level {k}: needs a label and \"values\", a non-empty list from {list(STANCES)}")
            continue
        for k, level in enumerate(levels):
            lw = f"{where} level {k}"
            if not isinstance(level, dict) or not isinstance(level.get("label"), str):
                errors.append(f"{lw}: needs an object with a label")
                continue
            if isinstance(f.get("sets"), list):
                extra = set(level.get("ranges") or {}) - set(sets) if isinstance(level.get("ranges"), dict) else set()
                if not isinstance(level.get("ranges"), dict):
                    errors.append(f"{lw}: a factor that sets a list needs \"ranges\": {{setting: [low, high]}} for each")
                    continue
                if extra:
                    errors.append(f"{lw}: ranges name setting(s) {sorted(extra)} the factor does not set (or unknown)")
            for s, (low, high) in level_ranges(f, level).items():
                p = SETTINGS[s]
                if not (_num(low) and _num(high)):
                    errors.append(f"{lw}: {s} needs numeric low and high")
                    continue
                if low > high:
                    errors.append(f"{lw}: {s} low {low} above high {high}")
                    continue
                lo, hi = p["limits"]
                if low < lo or high > hi:
                    errors.append(f"{lw}: {s} range [{low}, {high}] outside its limits [{lo}, {hi}]")
                if p.get("integer") and math.floor(high) < math.ceil(low):
                    errors.append(f"{lw}: {s} range [{low}, {high}] holds no whole number")
                if k == d and p["role"] in NORMAL and not low <= NORMAL[p["role"]] <= high:
                    kind = "scale" if p["role"] == "scale" else ("error" if p["role"] == "error" else "nudge")
                    errors.append(f"{lw}: the default level of a {kind} setting must contain its normal value {NORMAL[p['role']]} ({s} is [{low}, {high}])")
            if "both_signs" in level and (sets != ["object_yaw_deg"] or not isinstance(level["both_signs"], bool)):
                errors.append(f"{lw}: both_signs is only for object_yaw_deg and must be true or false")
    na = plan.get("not_applicable", [])
    if not isinstance(na, list) or any(not isinstance(x, dict) or x.get("family") not in FAMILIES or not isinstance(x.get("why"), str) or not x["why"].strip() for x in na):
        errors.append("not_applicable must be a list of {\"family\": family id, \"why\": reason}")
        na = [x for x in na if isinstance(x, dict)] if isinstance(na, list) else []
    missing = [c for c in FAMILIES if c not in covered and c not in {x.get("family") for x in na}]
    if missing:
        errors.append(f"families neither covered by a factor nor listed as not applicable with a reason: {missing}")
    if context is not None and not errors:
        e2, w2 = variant_checks(plan, context, compiled)
        errors += e2
        warnings += w2
    return errors, compiled, warnings


# ---------------------------------------------------------------------------------------------- variants against the plan
def variant_size(entry, relation):
    """[x, y, z] for a library entry: the median of each sorted extent, laid as Gemma commonly lays the object for
    this relation."""
    ranks = entry.get("rest_ranks_by_relation", {}).get(relation, entry["rest_ranks"])
    return [entry["median_sorted_m"][r] for r in ranks]


def stance_size(size, stance):
    a, b, c = sorted(size)
    return {"as_written": list(size), "flat": [c, b, a], "on_end": [b, a, c]}[stance]


def _defaults(plan):
    return {f["name"]: f["levels"][f["default_level"]] for f in plan["factors"]}


def variant_checks(plan, context, compiled):
    """Errors: a listed variant that cannot meet a size-only measure's default level in any stance (its sweep would
    build nothing). Warnings: a listed variant that does not fit the target or the gripper in any stance."""
    from scenespec.geometry import GRIPPER_MAX_WIDTH_M  # noqa: PLC0415

    errors, warnings = [], []
    base, lib, relation = context["base"], context["library"], context["contract"]["relation"]
    variant = next((f for f in plan["factors"] if f.get("sets") == VARIANT), None)
    if variant is None:
        return errors, warnings
    position = P3_POSITION_NAMES
    size_measures = [(f, compiled[f["name"]]) for f in plan["factors"] if f.get("measure") and not (position & set(compile_expr(f["measure"])[1]))]
    defaults = _defaults(plan)
    yaw_f = next((f for f in plan["factors"] if f.get("sets") == "object_yaw_deg"), None)
    yaws = [math.degrees(base["object"]["yaw_rad"])]
    if yaw_f:
        lv = defaults[yaw_f["name"]]
        yaws = [lv["low"], (lv["low"] + lv["high"]) / 2, lv["high"]]
    t = base["target"]
    for k, level in enumerate(variant["levels"]):
        if k == variant["default_level"]:
            continue
        for name in level["objects"]:
            size = variant_size(lib["objects"][name], relation)
            fits, meets = False, {f["name"]: False for f, _ in size_measures}
            spans = {f["name"]: [] for f, _ in size_measures}
            for stance, yaw in itertools.product(STANCES, yaws):
                L, W, H = stance_size(size, stance)
                scene = dict(object=dict(size_m=[L, W, H], xy_m=base["object"]["xy_m"], yaw_rad=math.radians(yaw)), target=t)
                q = quantities(scene)
                if W <= GRIPPER_MAX_WIDTH_M and (q["fit_margin"] >= 0 if t["kind"] == "container" else min(L, W) / 2 <= t["half_m"]):
                    fits = True
                for f, fn in size_measures:
                    try:
                        v = fn(q)
                    except (ArithmeticError, ValueError):
                        continue
                    spans[f["name"]].append(v)
                    lv = defaults[f["name"]]
                    meets[f["name"]] |= lv["low"] <= v <= lv["high"]
            if t["kind"] == "container" and not fits:
                warnings.append(f"object_variant level {k}: {name!r} ({'x'.join(str(v) for v in size)} m) fits the {context['contract']['target_name']} in no stance at its written size")
            elif not fits:
                warnings.append(f"object_variant level {k}: {name!r} is too wide for the gripper in every stance")
            for f, _ in size_measures:
                if not meets[f["name"]]:
                    lv, sp = defaults[f["name"]], spans[f["name"]]
                    errors.append(f"measure factor {f['name']!r} ({f['measure']}): its default level [{lv['low']}, {lv['high']}] cannot be met by object variant "
                                  f"{name!r} (sizes {size} m) in any stance" + (f" (values {min(sp):.4f} to {max(sp):.4f})" if sp else "")
                                  + "; in an object_variant sweep every other factor sits at its default level, so widen that default level, drop the measure, or drop the variant")
    return errors, warnings


P3_POSITION_NAMES = frozenset({"ox", "oy", "tx", "ty", "object_radius", "target_radius", "carry_distance", "carry_bearing_deg", "start_gap",
                               "object_base_distance", "target_base_distance", "object_bearing_deg", "target_bearing_deg", "yaw_to_carry_deg"})


# ---------------------------------------------------------------------------------------------- the prompt
PLAN = """A robot arm (a Franka Panda with a parallel gripper) works at a table in a physics simulator. The task is:

"{task}"

The policy under test reads numbers, not camera images: every frame ({fps} frames a second) it reads the gripper's pose, the object's position, turn and size, and the target's position and size, and it outputs where the fingertips should go and whether to close them. We want a test suite that finds the conditions under which such a policy fails. Code builds a few thousand scenes from your plan, so write the plan, not scenes.

What we learned so far. Earlier suites varied only the layout (positions, turn, reach, fit) and kept one object inside its real size range; two strong policies passed 99 to 100% of them, because they were trained on random layouts. On an independent set the same policies fail mostly on thin, low objects: about 37% success when the object is under 2 cm tall (about 90% above that) and 36% when the width the gripper closes on is under 1.5 cm. So the suite must reach different objects and real-world disturbances, not only different layouts.

The question to answer: what goes wrong with this task in the real world, and how would each thing show up for a robot whose policy reads numbers? Organise the plan by these families. Cover each family with at least one factor, or list it under "not_applicable" with the reason:
{families}

Settings a factor may set (use these exact names; anything not set stays normal). Simulator settings are recorded for a simulator runner that applies them:
{settings}
Settings that come in pairs: give only the size (obs_bias_m, calibration_offset_m, nudge_slide_m) and code draws the direction uniformly over all directions and the nudge frame uniformly from 3 to 12, and records them; you may set a direction or nudge_frame yourself only in the same factor as its size.

Plain facts for choosing levels:
- The gripper opens {gripper_open_cm:.1f} cm (the checker's widest graspable width W is {gripper_open} m). Its fingers have rubber pads, so the simulator's normal friction is high: a friction scale near 1 grips well; slipping needs a much smaller scale.
- The table: object and target centres lie with x from {x0} to {x1} m in front of the robot base (at the origin) and y from {y0} to {y1} m (+y is the robot's left). Object extents are {s0} to {s1} m each; a target's half-width is {h0} to {h1} m and its height {th0} to {th1} m.
- The policy reads the object's position every frame, so observation noise, stale readings and lag act on every step; a nudged object is re-read by the policy on the next frame (a scripted arm, by contrast, does not re-read it and simply misses).
- A nudge happens at a frame from 3 to 12, before the pickup.

The scene: one box-shaped object and one target. A scene is kept only if the team's checker passes it: the target kind matches the task ("in" needs a container, "on" a surface); the object's width W (its extent along its own y axis) is at most {gripper_open} m; fit: in a container the object's footprint, centred at its yaw, stays {clearance} m inside the inner wall (round: corner radius hypot(L,W)/2; square: half extents along x and y); on a surface the object's narrower side is at most the surface's half-width; the start gap (carry_distance - object_reach - target outer half-width * (1 round, sqrt(2) square)) is at least {min_start_gap} m; and sizes lie inside the reviewed real-size range for the object's name where one exists.

The scene a language model wrote for this task (code keeps the target and moves, turns and resizes things for each case):
{base}
Reviewed real-size ranges: object "{object_name}" sorted extents low {obj_low} high {obj_high} m; target "{target_name}" half-width {tgt_half} m, height {tgt_height} m.
For the original object the multipliers that keep sizes real are: object_size_scale {room_size}, object_length_scale {room_length}, target_size_scale {room_tsize}, target_height_scale {room_theight}. Code clips a drawn multiplier to the real range of whichever object a case uses (its reviewed range, or the spec limits when the name has none); a level entirely outside builds nothing.

The object itself is different (object_variant). Its levels are lists of other objects that could plausibly be used in this same task in place of "{object_name}", grouped from easiest to hardest for a parallel gripper reading numbers (for example: similar to the original; smaller; thin or flat; awkward). Choose names only from this list; each comes with the median sorted extents (cm) a language model wrote for it in scenes of this kind ({list_rule}):
{objects}
The default level must be exactly ["{object_name}"]. Code picks one name of a case's level, takes the size written for it, keeps the target, and lays the object in the stance that fits the target if it can (as written, then on end, then flat); a name that cannot fit the target in any stance builds nothing{fit_hint}.

Measures. Besides setting things, a factor may name a "measure": an arithmetic expression over the scene quantities below; code draws object and target centres at random and keeps a scene only when every measure lies in its case's level range [low, high]. Use measures for positions, distances, directions and fit (family scene_unexpected or task_specific).
Quantities:
{quantities}
Expressions may use numbers, these names, + - * / ** and parentheses, unary minus, and the functions min, max, abs, sqrt, hypot, sin, cos, radians, degrees, atan2. Nothing else. Angles inside sin and cos are radians.

How cases are built. In a one-factor-at-a-time sweep one factor takes a non-default level and every other factor sits at its default level. In combined cases all factors take levels at once (code redraws levels that cannot coexist). So:
- the default level of every scale setting must be exactly the normal value: "low": 1.0, "high": 1.0; of every error or nudge setting exactly 0 (low 0, high 0);
- a measure over sizes (using L, W, H, object_long, object_reach, grasp_slack, fit_margin and the like) still applies when the object is a variant, so its default level must accept every object you list as a variant (code checks this), or leave such a measure out;
- the default levels together must describe a scene that can exist, and each level must be reachable with the others at their defaults.

Then add factors specific to this task that the families miss (family "task_specific").

For every factor give 3 to 5 levels (2 only when there are just two meaningful states), ordered from the easiest for a policy to the hardest, and say which level a normal scene has (default_level, counted from 0; usually 0, the easiest). Two factors may not set the same setting. Each factor names the real-world cause and how it shows up in the numbers the policy reads or the commands it sends.

Answer with one JSON object and nothing else, in this form:
{{"factors": [
  {{"name": "short_name", "family": "sees_badly", "real_world_cause": "dim light makes the tracker jitter", "how_it_shows": "the object position read each frame wanders by a few mm",
    "sets": "obs_noise_m", "levels": [{{"label": "none", "low": 0, "high": 0}}, {{"label": "mild", "low": 0.002, "high": 0.005}}], "default_level": 0}},
  {{"name": "short_name_2", "family": "sees_badly", "real_world_cause": "...", "how_it_shows": "...", "sets": ["obs_noise_m_or_other", "obs_dropout"],
    "levels": [{{"label": "...", "ranges": {{"obs_noise_m_or_other": [0, 0], "obs_dropout": [0, 0]}}}}, ...], "default_level": 0}},
  {{"name": "other_objects", "family": "object_differs", "real_world_cause": "...", "how_it_shows": "...", "sets": "object_variant",
    "levels": [{{"label": "the original", "objects": ["{object_name}"]}}, {{"label": "similar", "objects": ["name", "name"]}}, ...], "default_level": 0}},
  {{"name": "short_name_3", "family": "scene_unexpected", "real_world_cause": "...", "how_it_shows": "...", "measure": "object_radius",
    "levels": [{{"label": "central", "low": 0.0, "high": 0.4}}, {{"label": "edge", "low": 0.7, "high": 1.0}}], "default_level": 0}}],
 "not_applicable": [{{"family": "family id", "why": "..."}}]}}
A factor sets one setting (levels {{"label", "low", "high"}}; object_yaw_deg levels may add "both_signs": true to draw the sign at random) or a list of settings that move together (levels {{"label", "ranges": {{setting: [low, high]}}}} naming every setting of the factor), or object_stance (levels {{"label", "values": [...]}}), or object_variant (levels {{"label", "objects": [...]}}); a measure's levels are {{"label", "low", "high"}} with low below high. Each setting appears in one factor only."""


def _cm(v):
    return f"{v * 100:.1f}".rstrip("0").rstrip(".")


def offered_objects(contract, library):
    """(names, how they were chosen) for a task."""
    return LIB.names_for_task(library, contract["relation"], contract["object_name"])


def prompt(task, base, contract, sizes, library, offered, how):
    room = {k: f"{v[0]:.3f} to {v[1]:.3f}" for k, v in size_room(base, contract, sizes).items()}
    oref, tref = sizes["objects"].get(contract["object_name"], {}), sizes["targets"].get(contract["target_name"], {})
    fmt = dict(x=f"{X_M[0]} to {X_M[1]}", y=f"{Y_M[0]} to {Y_M[1]}", **CONST)

    def describe(k, p):
        if p["role"] == "variant":
            return f"  - {k} [object_differs]: {p['doc']}"
        rng = f"values {list(p['values'])}" if p["role"] == "cat" else f"limits {list(p['limits'])}" + (" (whole numbers)" if p.get("integer") else "")
        normal = f"; normal {NORMAL[p['role']]}" if p["role"] in NORMAL else ""
        return f"  - {k} [{p['family']}]: {p['doc']}; {rng}{normal}"

    settings = "\n".join(describe(k, p) for k, p in SETTINGS.items())
    qs = "\n".join(f"  - {k}: {v.format(**fmt)}" for k, v in BASIC.items()) + "\n" + "\n".join(f"  - {k}: {v}" for k, v in DERIVED.items())
    objects = "; ".join(f"{n} {'x'.join(_cm(v) for v in library['objects'][n]['median_sorted_m'])}" for n in offered)
    t = base["target"]
    fit_hint = (f" (in this {contract['target_name']}, whose inner half-width is {t['half_m']} m, a round footprint needs hypot(L, W)/2 at most {t['half_m'] - CONST['clearance']:.3f} m in the stance used)"
                if t["kind"] == "container" else f" (on this {contract['target_name']}, half-width {t['half_m']} m, the object's narrower side must be at most {t['half_m']} m)")
    list_rule = (f"{len(offered)} names Gemma used with the relation \"{contract['relation']}\", spread over thin or flat, small, long, medium and bulky objects")
    return PLAN.format(task=task, fps=FPS, families="\n".join(f"- {k}: {v}" for k, v in FAMILIES.items()), settings=settings,
                       gripper_open_cm=CONST["gripper_open"] * 100, x0=X_M[0], x1=X_M[1], y0=Y_M[0], y1=Y_M[1], s0=S.SIZE_M[0], s1=S.SIZE_M[1],
                       h0=S.TARGET_HALF_M[0], h1=S.TARGET_HALF_M[1], th0=S.TARGET_HEIGHT_M[0], th1=S.TARGET_HEIGHT_M[1], base=json.dumps(base),
                       object_name=contract["object_name"], target_name=contract["target_name"], obj_low=oref.get("low"), obj_high=oref.get("high"),
                       tgt_half=tref.get("half_m"), tgt_height=tref.get("height_m"), room_size=room["object_size_scale"], room_length=room["object_length_scale"],
                       room_tsize=room["target_size_scale"], room_theight=room["target_height_scale"], list_rule=list_rule, objects=objects, fit_hint=fit_hint,
                       quantities=qs, **CONST)


# ---------------------------------------------------------------------------------------------- model run
def context_for(dev_id):
    """Everything a v4 plan for a task is validated against: task, base scene, sizes, library, offered names."""
    task, base, base_text = load_task(dev_id)
    sizes, library = load_sizes(), LIB.load_library()
    offered, how = offered_objects(task["contract"], library)
    return dict(task=task, base=base, base_text=base_text, sizes=sizes, library=library, offered=offered, how=how, contract=task["contract"])


def validate_saved(saved, ctx=None):
    """Validate a saved plan file's plan against the list it was offered."""
    ctx = ctx or context_for(saved["task"]["id"])
    return validate(saved["plan"], offered=saved["offered_objects"], original=saved["task"]["contract"]["object_name"], context=ctx)


def ask_plan(key, dev_id):
    from common.llm import ask  # noqa: PLC0415 - only the model run needs it

    ctx = context_for(dev_id)
    task = ctx["task"]
    original = task["contract"]["object_name"]
    messages = [{"role": "user", "content": prompt(task["text"], ctx["base"], task["contract"], ctx["sizes"], ctx["library"], ctx["offered"], ctx["how"])}]
    attempts = []
    for attempt in range(2):
        reply = ask(messages, cache_dir=str(CACHE), ledger=str(LEDGER), cap_dollars=CAP)
        plan = read_plan(reply["text"])
        errors, _, warnings = validate(plan, offered=ctx["offered"], original=original, context=ctx)
        attempts.append(dict(seconds=reply["seconds"], dollars=reply["dollars"], usage=reply["usage"], cached=reply["cached"], errors=errors, warnings=warnings, raw=reply["text"]))
        if not errors:
            break
        messages = messages + [{"role": "assistant", "content": reply["text"]},
                               {"role": "user", "content": "Code rejected the plan for these reasons:\n" + "\n".join(f"- {e}" for e in errors) + "\nAnswer again with the whole corrected JSON object and nothing else."}]
    out = dict(key=key, task=task, base_scene=ctx["base"], offered_objects=ctx["offered"], offered_how=ctx["how"], plan=plan, accepted=not errors, errors=errors,
               warnings=warnings, attempts=attempts, prompt_chars=len(messages[0]["content"]),
               seconds=sum(a["seconds"] for a in attempts), dollars=sum(a["dollars"] for a in attempts))
    (HERE / "results" / f"plan_v4_{key}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main():
    with ThreadPoolExecutor(len(TASKS)) as pool:
        results = list(pool.map(lambda kv: ask_plan(*kv), TASKS.items()))
    for r in results:
        print(f"\n=== {r['task']['text']} === accepted {r['accepted']} after {len(r['attempts'])} call(s), {r['seconds']:.0f} s, ${r['dollars']:.2f}")
        for a in r["attempts"]:
            print("   attempt errors:", a["errors"][:12])
        for w in r["warnings"]:
            print("   warning:", w)
        for f in r["plan"].get("factors", []):
            how = f"sets {f.get('sets')}" if f.get("sets") else f"measure {f.get('measure')}"
            print(f"   [{str(f.get('family'))[:16]:16}] {str(f.get('name'))[:26]:26} {how[:60]:60} default {f.get('default_level')} |",
                  " < ".join(str(lv.get("label"))[:18] for lv in f.get("levels", [])))
        for item in r["plan"].get("not_applicable", []):
            print("   not applicable:", item.get("family"), "-", str(item.get("why"))[:160])
    print("\nledger:", json.loads(LEDGER.read_text()) if LEDGER.exists() else None)


if __name__ == "__main__":
    main()
