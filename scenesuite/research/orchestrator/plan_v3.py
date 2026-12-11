"""Orchestrator, plan format 3: a test plan whose every factor code can execute.

A factor either SETS one parameter the builder controls directly (drawn from the level's range), or names a MEASURE:
an arithmetic expression over scene quantities whose value must fall in the level's range. Measures are evaluated by
a small evaluator built on Python's `ast` (never eval/exec on model text). The validator rejects a plan with the reasons.

Bounds and checker constants are read from the team's package (halo-private/scenespec), never retyped.

    cd sim-probes && OPENAI_API_KEY=... python3 orchestrator/plan_v3.py          # ask astra for both plans

Writes orchestrator/results/plan_v3_<task>.json. The key is read from the environment and never printed.
"""
import ast
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private")
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(TEAM))
from scenespec import geometry as G  # noqa: E402
from scenespec import spec as S  # noqa: E402

CACHE, LEDGER, CAP = HERE / "cache", HERE / "results" / "ledger_v3.json", 3.0
SIZES_PATH = TEAM / "scenespec" / "data" / "sizes_v3_names_reviewed.json"
DEV_PATH = TEAM / "scenespec" / "data" / "dev_v0_plus_dev2_v0.jsonl"
ANSWERS_PATH = TEAM / "scenespec" / "results" / "modal" / "m_clean4.json"

# The two tasks of the run: a long object into a mug (Gemma stands it on end) and a spoon onto a plate.
TASKS = {"marker_in_mug": "dev_v0_0145", "spoon_on_plate": "dev_v0_0094"}

# ---------------------------------------------------------------------------------------------- constants from the team
X_M, Y_M, YAW_DEG = S.X_M, S.Y_M, tuple(math.degrees(v) for v in S.YAW_RAD)
CONST = dict(gripper_open=G.GRIPPER_MAX_WIDTH_M, clearance=G.FIT_CLEARANCE_M, wall=G.WALL_M, min_start_gap=G.START_GAP_M)
CX, HX, HY = (X_M[0] + X_M[1]) / 2, (X_M[1] - X_M[0]) / 2, (Y_M[1] - Y_M[0]) / 2        # table centre 0.5, half spans 0.2 and 0.3

# ---------------------------------------------------------------------------------------------- directly set parameters
# kind "num": a level is {"low","high"} inside `limits`; kind "cat": a level is {"values": [...]} from `values`.
PARAMS = {
    "object_yaw_deg": dict(kind="num", limits=(-90.0, 90.0), applies="scene",
                           doc="the object's turn about the vertical axis in degrees (0 = its length along +x, away from the robot). A level may add \"both_signs\": true to draw the sign at random, so [40, 70] gives -70..-40 or 40..70"),
    "object_size_scale": dict(kind="num", limits=(0.25, 4.0), applies="scene", doc="multiplier on all three object extents the language model wrote"),
    "object_length_scale": dict(kind="num", limits=(0.25, 4.0), applies="scene", doc="multiplier on the object's longest extent only"),
    "target_size_scale": dict(kind="num", limits=(0.25, 4.0), applies="scene", doc="multiplier on the target's half-width (inner half-width of a container)"),
    "target_height_scale": dict(kind="num", limits=(0.25, 4.0), applies="scene", doc="multiplier on the target's height (wall height of a container, thickness of a surface)"),
    "object_stance": dict(kind="cat", values=("as_written", "flat", "on_end"), applies="scene",
                          doc="as_written keeps the extents as written; flat lays the object on its largest face (longest extent along its own x, smallest vertical); on_end stands it on its smallest face (longest extent vertical)"),
    "friction_table": dict(kind="num", limits=(0.0, 2.0), applies="simulator", doc="friction coefficient between object and table (recorded for the runner)"),
    "friction_finger": dict(kind="num", limits=(0.0, 2.0), applies="simulator", doc="friction coefficient between object and fingers (recorded for the runner)"),
    "object_mass_scale": dict(kind="num", limits=(0.1, 10.0), applies="simulator", doc="multiplier on the object mass the compiler derives from its volume (recorded for the runner)"),
    "state_noise_m": dict(kind="num", limits=(0.0, 0.05), applies="simulator", doc="standard deviation in metres of Gaussian noise on every position and size the policy reads (recorded for the runner)"),
    "gripper_start_offset_m": dict(kind="num", limits=(0.0, 0.4), applies="simulator", doc="horizontal distance of the gripper's start from its standard start pose; code also draws a random direction (recorded for the runner)"),
    "distractor_count": dict(kind="num", limits=(0, 3), applies="other_objects", integer=True, doc="number of other objects on the table, an integer 0 to 3 (recorded for a later step)"),
    "distractor_kind": dict(kind="cat", values=("unrelated", "like_object", "like_target"), applies="other_objects", doc="what the other objects are (recorded for a later step)"),
    "distractor_placement": dict(kind="cat", values=("far", "beside_object", "between", "beside_target"), applies="other_objects", doc="where the other objects stand (recorded for a later step)"),
}

# ---------------------------------------------------------------------------------------------- quantities for measures
BASIC = {
    "ox": "object centre x (m), table bounds {x}", "oy": "object centre y (m), table bounds {y}", "tx": "target centre x (m)", "ty": "target centre y (m)",
    "L": "object extent along its own x axis as it rests (m; the axis the yaw turns)", "W": "object extent across, along its own y axis (m; the width the gripper closes on)",
    "H": "object height as it rests (m)", "yaw_deg": "object turn in degrees",
    "target_half": "target half-width or radius (m; inner, for a container)", "target_height": "container wall height or surface thickness (m)",
    "is_container": "1 for a container, 0 for a flat surface", "is_round": "1 for a round target, 0 for square",
    "gripper_open": "widest gripper opening the checker allows, {gripper_open} m", "clearance": "fit clearance inside a container, {clearance} m",
    "wall": "container wall thickness the compiler builds, {wall} m", "min_start_gap": "smallest start gap the checker allows, {min_start_gap} m",
}
DERIVED = {
    "object_radius": "max(abs(ox-0.5)/0.2, abs(oy)/0.3): 0 at the table centre, 1 on its edge",
    "target_radius": "max(abs(tx-0.5)/0.2, abs(ty)/0.3)",
    "carry_distance": "hypot(tx-ox, ty-oy), centre to centre (m)",
    "carry_bearing_deg": "degrees(atan2(ty-oy, tx-ox)) in (-180, 180]: 0 = straight away from the robot (+x), 90 = toward the robot's left (+y), -90 = right, 180 = toward the robot",
    "object_half_x": "half extent of the object's footprint along world x at its yaw: (L*|cos|+W*|sin|)/2",
    "object_half_y": "half extent of the footprint along world y: (L*|sin|+W*|cos|)/2",
    "object_reach": "hypot(L, W)/2, the footprint's corner radius",
    "object_long": "max(L, W, H)",
    "start_gap": "the checker's start gap: carry_distance - object_reach - (target_half + wall*is_container) * (1 if round else sqrt(2)); must be >= min_start_gap",
    "fit_margin": "target_half - clearance*is_container - (object_reach if round else max(object_half_x, object_half_y)): room left when the object, at its current yaw, is centred on the target; a container needs >= 0; on a surface a negative value is overhang",
    "grasp_slack": "gripper_open - W",
    "object_base_distance": "hypot(ox, oy), distance from the robot base", "target_base_distance": "hypot(tx, ty)",
    "object_bearing_deg": "degrees(atan2(oy, ox)), direction of the object seen from the robot base", "target_bearing_deg": "degrees(atan2(ty, tx))",
    "yaw_to_carry_deg": "acute angle (0 to 90) between the object's longer horizontal side and the carry direction",
}
NAMES = frozenset(BASIC) | frozenset(DERIVED)
FUNCS = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "hypot": math.hypot, "sin": math.sin, "cos": math.cos,
         "radians": math.radians, "degrees": math.degrees, "atan2": math.atan2}
FUNC_ARGS = {"min": (1, 8), "max": (1, 8), "abs": (1, 1), "sqrt": (1, 1), "hypot": (1, 8), "sin": (1, 1), "cos": (1, 1), "radians": (1, 1), "degrees": (1, 1), "atan2": (2, 2)}


def quantities(scene):
    """Every measure quantity of a scene given as the team's spec dict ({"object": ..., "target": ...})."""
    o, t = scene["object"], scene["target"]
    L, W, H = (float(v) for v in o["size_m"])
    ox, oy = (float(v) for v in o["xy_m"])
    tx, ty = (float(v) for v in t["xy_m"])
    yaw = float(o["yaw_rad"])
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    q = dict(ox=ox, oy=oy, tx=tx, ty=ty, L=L, W=W, H=H, yaw_deg=math.degrees(yaw), target_half=float(t["half_m"]), target_height=float(t["height_m"]),
             is_container=1.0 if t["kind"] == "container" else 0.0, is_round=1.0 if t["footprint"] == "round" else 0.0, **CONST)
    q["object_radius"] = max(abs(ox - CX) / HX, abs(oy) / HY)
    q["target_radius"] = max(abs(tx - CX) / HX, abs(ty) / HY)
    q["carry_distance"] = math.hypot(tx - ox, ty - oy)
    q["carry_bearing_deg"] = math.degrees(math.atan2(ty - oy, tx - ox))
    q["object_half_x"], q["object_half_y"] = (L * c + W * s) / 2, (L * s + W * c) / 2
    q["object_reach"] = math.hypot(L, W) / 2
    q["object_long"] = max(L, W, H)
    outer = q["target_half"] + CONST["wall"] * q["is_container"]
    q["start_gap"] = q["carry_distance"] - q["object_reach"] - outer * (1.0 if q["is_round"] else math.sqrt(2))
    need = q["object_reach"] if q["is_round"] else max(q["object_half_x"], q["object_half_y"])
    q["fit_margin"] = q["target_half"] - CONST["clearance"] * q["is_container"] - need
    q["grasp_slack"] = CONST["gripper_open"] - W
    q["object_base_distance"], q["target_base_distance"] = math.hypot(ox, oy), math.hypot(tx, ty)
    q["object_bearing_deg"], q["target_bearing_deg"] = math.degrees(math.atan2(oy, ox)), math.degrees(math.atan2(ty, tx))
    axis = q["yaw_deg"] + (0.0 if L >= W else 90.0)
    q["yaw_to_carry_deg"] = abs((q["carry_bearing_deg"] - axis + 90.0) % 180.0 - 90.0)
    return q


# ---------------------------------------------------------------------------------------------- safe expression evaluator
class ExprError(ValueError):
    """An expression that is not plain arithmetic over the whitelisted names and functions."""


MAX_EXPR_CHARS, MAX_NODES = 400, 80
_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}


def compile_expr(text):
    """(function of a quantities dict -> float, sorted names used). Raises ExprError with the reason. The function
    raises ArithmeticError/ValueError on division by zero, overflow, a complex or non-finite result."""
    if not isinstance(text, str) or not text.strip():
        raise ExprError("empty expression")
    if len(text) > MAX_EXPR_CHARS:
        raise ExprError(f"longer than {MAX_EXPR_CHARS} characters")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as error:
        raise ExprError(f"does not parse: {error.msg}") from None
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ExprError(f"more than {MAX_NODES} syntax nodes")
    used = set()

    def build(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ExprError(f"constant {node.value!r} is not a number")
            value = float(node.value)                     # floats only: a ** b overflows instead of building a huge integer
            return lambda q: value
        if isinstance(node, ast.Name):
            if node.id not in NAMES:
                raise ExprError(f"unknown name {node.id!r}")
            used.add(node.id)
            name = node.id
            return lambda q: q[name]
        if isinstance(node, ast.BinOp):
            op = _BINOPS.get(type(node.op))
            if op is None:
                raise ExprError(f"operator {type(node.op).__name__} is not allowed")
            left, right = build(node.left), build(node.right)
            return lambda q: op(left(q), right(q))
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                inner = build(node.operand)
                return lambda q: -inner(q)
            if isinstance(node.op, ast.UAdd):
                return build(node.operand)
            raise ExprError(f"unary {type(node.op).__name__} is not allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ExprError("only calls of a plain function name are allowed (no attributes)")
            if node.func.id not in FUNCS:
                raise ExprError(f"function {node.func.id!r} is not allowed")
            if node.keywords:
                raise ExprError(f"{node.func.id}() takes no keyword arguments")
            if any(isinstance(a, ast.Starred) for a in node.args):
                raise ExprError("starred arguments are not allowed")
            lo, hi = FUNC_ARGS[node.func.id]
            if not lo <= len(node.args) <= hi:
                raise ExprError(f"{node.func.id}() takes {lo} to {hi} arguments, got {len(node.args)}")
            fn, args = FUNCS[node.func.id], [build(a) for a in node.args]
            return lambda q: fn(*[a(q) for a in args])
        if isinstance(node, ast.Attribute):
            raise ExprError("attribute access is not allowed")
        raise ExprError(f"{type(node).__name__} is not arithmetic")

    body = build(tree.body)

    def run(q):
        value = body(q)
        if isinstance(value, complex) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ArithmeticError(f"result {value!r} is not a finite real number")
        return float(value)

    return run, sorted(used)


# ---------------------------------------------------------------------------------------------- checklist and validator
CHECKLIST = {
    "object_position": "object position", "object_rotation": "object rotation (yaw)", "object_size": "object size within what is real for this object",
    "object_stance": "whether the object lies flat or stands on end", "target_position": "target position", "target_size_fit": "target size and how tight the fit is",
    "carry": "distance and direction from the object to the target", "distractor_count": "number of other objects on the table",
    "distractor_kind": "kind of other objects (unrelated, easily confused with the object, easily confused with the target)",
    "distractor_placement": "where the other objects stand (far away, beside the object, between object and target, beside the target)",
    "friction": "friction", "object_mass": "object mass", "state_noise": "noise on the numbers the policy reads", "gripper_start": "where the gripper starts",
}
MIN_LEVELS, MAX_LEVELS = 2, 5


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(plan):
    """(errors, compiled) — errors is a list of reasons (empty when the plan is accepted); compiled maps a measure
    factor's name to its compiled function."""
    errors, compiled = [], {}
    if not isinstance(plan, dict) or not isinstance(plan.get("factors"), list) or not plan["factors"]:
        return ["the answer has no non-empty \"factors\" list"], compiled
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
        if f.get("family") not in ("standard", "task_specific"):
            errors.append(f"{where}: family must be \"standard\" or \"task_specific\"")
        has_set, has_measure = "sets" in f and f["sets"] is not None, "measure" in f and f["measure"] is not None
        if has_set == has_measure:
            errors.append(f"{where}: give exactly one of \"sets\" and \"measure\"" + (" (it has both)" if has_set else " (it has neither)"))
            continue
        levels = f.get("levels")
        if not isinstance(levels, list) or not MIN_LEVELS <= len(levels) <= MAX_LEVELS:
            errors.append(f"{where}: needs {MIN_LEVELS} to {MAX_LEVELS} levels")
            continue
        param = None
        if has_set:
            param = PARAMS.get(f["sets"])
            if param is None:
                errors.append(f"{where}: sets unknown parameter {f['sets']!r}")
                continue
            if f["sets"] in setters:
                errors.append(f"{where}: parameter {f['sets']!r} is already set by factor {setters[f['sets']]!r}")
            setters[f["sets"]] = name
        else:
            try:
                compiled[name] = compile_expr(f["measure"])[0]
            except ExprError as error:
                errors.append(f"{where}: measure {f['measure']!r} rejected: {error}")
        for k, level in enumerate(levels):
            lw = f"{where} level {k}"
            if not isinstance(level, dict) or not isinstance(level.get("label"), str):
                errors.append(f"{lw}: needs an object with a label")
                continue
            categorical = param is not None and param["kind"] == "cat"
            if categorical:
                values = level.get("values")
                if not isinstance(values, list) or not values or any(v not in param["values"] for v in values):
                    errors.append(f"{lw}: needs \"values\", a non-empty list from {list(param['values'])}")
                continue
            low, high = level.get("low"), level.get("high")
            if not (_num(low) and _num(high)):
                errors.append(f"{lw}: needs numeric \"low\" and \"high\"")
                continue
            if low > high or (param is None and low == high):
                errors.append(f"{lw}: low {low} must be " + ("below" if param is None else "at most") + f" high {high}")
                continue
            if param is not None:
                lo, hi = param["limits"]
                if low < lo or high > hi:
                    errors.append(f"{lw}: range [{low}, {high}] outside the parameter's limits [{lo}, {hi}]")
                if param.get("integer") and math.floor(high) < math.ceil(low):
                    errors.append(f"{lw}: range [{low}, {high}] holds no integer")
                if "both_signs" in level and (f["sets"] != "object_yaw_deg" or not isinstance(level["both_signs"], bool)):
                    errors.append(f"{lw}: both_signs is only for object_yaw_deg and must be true or false")
        d = f.get("default_level")
        if isinstance(d, bool) or not isinstance(d, int) or not 0 <= d < len(levels):
            errors.append(f"{where}: default_level {d!r} is not an index into its {len(levels)} levels")
        cov = f.get("covers", [])
        cov = [cov] if isinstance(cov, str) else cov
        if not isinstance(cov, list) or any(c not in CHECKLIST and c != "task_specific" for c in cov):
            errors.append(f"{where}: covers must list checklist ids from {list(CHECKLIST)} or \"task_specific\"")
        else:
            covered.update(cov)
    na = plan.get("not_applicable", [])
    if not isinstance(na, list) or any(not isinstance(x, dict) or not isinstance(x.get("factor"), str) for x in na):
        errors.append("not_applicable must be a list of {\"factor\": checklist id, \"why\": ...}")
        na = []
    missing = [c for c in CHECKLIST if c not in covered and c not in {x.get("factor") for x in na}]
    if missing:
        errors.append(f"checklist items neither covered by a factor nor listed as not applicable: {missing}")
    return errors, compiled


# ---------------------------------------------------------------------------------------------- the prompt
PLAN = """A robot arm (a Franka Panda with a parallel gripper) works at a table in a physics simulator. The task is:

"{task}"

The policy under test reads numbers, not images: the gripper's pose, the object's pose and size, and the target's position and size. We want a test suite that shows which scene conditions make such a policy fail. Code will build several hundred scenes from your plan, so do not write scenes: write the plan.

What a scene can express (these limits are the checker's own):
- The object is one box. Its centre lies on the table with x from {x0} to {x1} m (in front of the robot base at the origin) and y from {y0} to {y1} m (+y is the robot's left). It turns about the vertical axis by {yaw0:.0f} to {yaw1:.0f} degrees. Each extent is {s0} to {s1} m.
- One target: a container (inner half-width {h0} to {h1} m, wall height {th0} to {th1} m, walls {wall} m thick) or a flat surface, round or square, with a centre in the same x and y bounds.
- Code may also record other objects on the table and simulator settings for a later runner; those do not change the scene file.

A scene is kept only if the team's checker passes it:
- the target kind matches the task ("in" needs a container, "on" a surface);
- the object's width W (its extent along its own y axis) is at most {gripper_open} m, the widest the gripper can grasp;
- fit: in a container the object's footprint, centred at its current yaw, must stay {clearance} m inside the inner wall (round: corner radius hypot(L,W)/2; square: the footprint's half extents along x and y); on a surface the object's narrower side must be at most the surface's half-width;
- start gap: carry_distance - object_reach - (target outer half-width) * (1 for round, sqrt(2) for square) must be at least {min_start_gap} m, so the object does not start in or touching the goal;
- the object's sorted extents and the target's half-width and height must lie inside the reviewed real-size ranges for their names (below).

The scene a language model wrote for this task (code keeps what the things are and moves and resizes them for each case):
{base}
Reviewed real-size ranges: object "{object_name}" sorted extents low {obj_low} high {obj_high} m; target "{target_name}" half-width {tgt_half} m, height {tgt_height} m.
So the multipliers that keep sizes real are: object_size_scale {room_size}, object_length_scale {room_length}, target_size_scale {room_tsize}, target_height_scale {room_theight}. Code clips a drawn multiplier to these; a level entirely outside them builds nothing.

How a factor works. Each factor does exactly one of two things:
(a) "sets": one parameter code draws directly from the level's range, uniformly. Parameters (anything not set stays as the language model wrote it; simulator and other-object settings not set are left to the runner's defaults):
{params}
(b) "measure": an arithmetic expression over the scene quantities below. Code draws object and target centres at random over the table and keeps a scene only when every measure factor's value lies in that case's level range [low, high]. Use measures for anything about positions, distances, directions and fit.
Quantities:
{quantities}
Expressions may use numbers, these names, + - * / ** and parentheses, unary minus, and the functions min, max, abs, sqrt, hypot, sin, cos, radians, degrees, atan2. Nothing else: no comparisons, conditionals, attributes or other functions. Angles inside sin and cos are radians.

Standard checklist. Cover each item with at least one factor (list its id in the factor's "covers"), or list it under "not_applicable" with the reason:
{checklist}

Then add factors specific to this task that the checklist misses (family "task_specific", covers ["task_specific"]), each one either a parameter or a measure as above.

For every factor give 3 to 5 levels (2 only when there are just two meaningful states) ordered from the easiest for a policy to the hardest, and say which level a normal scene has (default_level, counted from 0). In a one-factor-at-a-time sweep every other factor sits at its default level at the same time, so the default levels together must describe a scene that can exist, and each level of each factor must be reachable with the others at their defaults. Prefer measure ranges wide enough that random positions land in them; a range the table cannot hold builds nothing. Two factors may not set the same parameter.

Answer with one JSON object and nothing else, in this form:
{{"factors": [
  {{"name": "short_name", "family": "standard", "covers": ["object_position"], "why_it_matters": "one phrase", "measure": "object_radius",
    "levels": [{{"label": "central", "low": 0.0, "high": 0.4}}, {{"label": "edge", "low": 0.7, "high": 1.0}}], "default_level": 0}},
  {{"name": "short_name_2", "family": "standard", "covers": ["object_stance"], "why_it_matters": "one phrase", "sets": "object_stance",
    "levels": [{{"label": "as written", "values": ["as_written"]}}, {{"label": "lying flat", "values": ["flat"]}}], "default_level": 0}}],
 "not_applicable": [{{"factor": "checklist id", "why": "..."}}]}}
A level of a measure or a numeric parameter is {{"label", "low", "high"}}; a level of object_stance, distractor_kind or distractor_placement is {{"label", "values"}}."""


def _room(base_vals, lows, highs, which):
    """The multiplier interval keeping the chosen extents (indices into sorted order) inside their reference."""
    lo, hi = 0.0, math.inf
    for i in which:
        if lows[i] is not None:
            lo = max(lo, lows[i] / base_vals[i])
        if highs[i] is not None:
            hi = min(hi, highs[i] / base_vals[i])
    return lo, hi


def size_room(base, contract, sizes):
    """Allowed multiplier intervals {param: (lo, hi)} from the reviewed references and the spec bounds."""
    ext = sorted(base["object"]["size_m"])
    ref = sizes["objects"].get(contract["object_name"]) or {"low": [None] * 3, "high": [None] * 3}
    low = [max(S.SIZE_M[0], v) if v is not None else S.SIZE_M[0] for v in ref["low"]]
    high = [min(S.SIZE_M[1], v) if v is not None else S.SIZE_M[1] for v in ref["high"]]
    t = base["target"]
    tref = sizes["targets"].get(contract["target_name"]) or {"half_m": [None, None], "height_m": [None, None]}
    th = [max(S.TARGET_HALF_M[0], tref["half_m"][0] or 0), min(S.TARGET_HALF_M[1], tref["half_m"][1] or math.inf)]
    tz = [max(S.TARGET_HEIGHT_M[0], tref["height_m"][0] or 0), min(S.TARGET_HEIGHT_M[1], tref["height_m"][1] or math.inf)]
    return {"object_size_scale": _room(ext, low, high, (0, 1, 2)), "object_length_scale": _room(ext, low, high, (2,)),
            "target_size_scale": (th[0] / t["half_m"], th[1] / t["half_m"]), "target_height_scale": (tz[0] / t["height_m"], tz[1] / t["height_m"])}


def prompt(task, base, contract, sizes):
    room = {k: f"{v[0]:.3f} to {v[1]:.3f}" for k, v in size_room(base, contract, sizes).items()}
    oref, tref = sizes["objects"].get(contract["object_name"], {}), sizes["targets"].get(contract["target_name"], {})
    fmt = dict(x=f"{X_M[0]} to {X_M[1]}", y=f"{Y_M[0]} to {Y_M[1]}", **CONST)
    params = "\n".join(f"  - {k}: {p['doc']}; " + (f"values {list(p['values'])}" if p["kind"] == "cat" else f"limits {list(p['limits'])}") for k, p in PARAMS.items())
    qs = "\n".join(f"  - {k}: {v.format(**fmt)}" for k, v in BASIC.items()) + "\n" + "\n".join(f"  - {k}: {v}" for k, v in DERIVED.items())
    return PLAN.format(task=task, x0=X_M[0], x1=X_M[1], y0=Y_M[0], y1=Y_M[1], yaw0=YAW_DEG[0], yaw1=YAW_DEG[1], s0=S.SIZE_M[0], s1=S.SIZE_M[1],
                       h0=S.TARGET_HALF_M[0], h1=S.TARGET_HALF_M[1], th0=S.TARGET_HEIGHT_M[0], th1=S.TARGET_HEIGHT_M[1], base=json.dumps(base),
                       object_name=contract["object_name"], target_name=contract["target_name"], obj_low=oref.get("low"), obj_high=oref.get("high"),
                       tgt_half=tref.get("half_m"), tgt_height=tref.get("height_m"), room_size=room["object_size_scale"], room_length=room["object_length_scale"],
                       room_tsize=room["target_size_scale"], room_theight=room["target_height_scale"], params=params, quantities=qs,
                       checklist="\n".join(f"- {k}: {v}" for k, v in CHECKLIST.items()), **CONST)


def read_plan(text):
    try:
        return json.loads(text[text.find("{"): text.rfind("}") + 1])
    except json.JSONDecodeError:
        return {}


# ---------------------------------------------------------------------------------------------- task loading
def load_sizes():
    return json.loads(SIZES_PATH.read_text())


def load_task(dev_id):
    """(task row, base scene dict, base scene text) for a development task, base = the donor-vote answer."""
    row = next(json.loads(line) for line in DEV_PATH.read_text().splitlines() if line.strip() and json.loads(line)["id"] == dev_id)
    answers = json.loads(ANSWERS_PATH.read_text())
    result = next(r for r in answers["donor_vote"]["results"] if r["id"] == dev_id)
    contract = dict(row["contract"], object_name=row["object_name"], target_name=row["target_name"])
    return dict(id=dev_id, text=row["text"], contract=contract, donor_vote_passed=result["passed"]), json.loads(result["output"]), result["output"]


def ask_plan(key, dev_id):
    from common.llm import ask  # noqa: PLC0415 - only the model run needs it

    task, base, _ = load_task(dev_id)
    sizes = load_sizes()
    messages = [{"role": "user", "content": prompt(task["text"], base, task["contract"], sizes)}]
    attempts = []
    for attempt in range(2):
        reply = ask(messages, cache_dir=str(CACHE), ledger=str(LEDGER), cap_dollars=CAP)
        plan = read_plan(reply["text"])
        errors, _ = validate(plan)
        attempts.append(dict(seconds=reply["seconds"], dollars=reply["dollars"], usage=reply["usage"], cached=reply["cached"], errors=errors, raw=reply["text"]))
        if not errors:
            break
        messages = messages + [{"role": "assistant", "content": reply["text"]},
                               {"role": "user", "content": "Code rejected the plan for these reasons:\n" + "\n".join(f"- {e}" for e in errors) + "\nAnswer again with the whole corrected JSON object and nothing else."}]
    out = dict(key=key, task=task, base_scene=base, plan=plan, accepted=not errors, errors=errors, attempts=attempts,
               seconds=sum(a["seconds"] for a in attempts), dollars=sum(a["dollars"] for a in attempts))
    (HERE / "results" / f"plan_v3_{key}.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def main():
    with ThreadPoolExecutor(len(TASKS)) as pool:
        results = list(pool.map(lambda kv: ask_plan(*kv), TASKS.items()))
    for r in results:
        print(f"\n=== {r['task']['text']} === accepted {r['accepted']} after {len(r['attempts'])} call(s), {r['seconds']:.0f} s, ${r['dollars']:.2f}")
        for a in r["attempts"]:
            print("   attempt errors:", a["errors"][:10])
        for f in r["plan"].get("factors", []):
            how = f"sets {f.get('sets')}" if f.get("sets") else f"measure {f.get('measure')}"
            print(f"   [{str(f.get('family'))[:8]:8}] {str(f.get('name'))[:28]:28} {how[:70]:70} default {f.get('default_level')} |",
                  " < ".join(str(lv.get("label"))[:18] for lv in f.get("levels", [])))
        for item in r["plan"].get("not_applicable", []):
            print("   not applicable:", item.get("factor"), "-", str(item.get("why"))[:120])
    print("\nledger:", json.loads(LEDGER.read_text()) if LEDGER.exists() else None)


if __name__ == "__main__":
    main()
