"""Scene quantities a plan's measures may use, and the arithmetic evaluator for a measure's expression.

Bounds and checker constants are read from the team's package, never retyped. Expressions are evaluated by a small
tree walker built on `ast`; model text is never passed to eval or exec.
"""

import ast
import math

from scenespec import geometry as G
from scenespec import spec as S

X_M, Y_M, YAW_DEG = S.X_M, S.Y_M, tuple(math.degrees(v) for v in S.YAW_RAD)
CONST = dict(
    gripper_open=G.GRIPPER_MAX_WIDTH_M, clearance=G.FIT_CLEARANCE_M, wall=G.WALL_M, min_start_gap=G.START_GAP_M
)
CX, HX, HY = (
    (X_M[0] + X_M[1]) / 2,
    (X_M[1] - X_M[0]) / 2,
    (Y_M[1] - Y_M[0]) / 2,
)  # table centre 0.5, half spans 0.2 and 0.3

BASIC = {
    "ox": "object centre x (m), table bounds {x}",
    "oy": "object centre y (m), table bounds {y}",
    "tx": "target centre x (m)",
    "ty": "target centre y (m)",
    "L": "object extent along its own x axis as it rests (m; the axis the yaw turns)",
    "W": "object extent across, along its own y axis (m; the width the gripper closes on)",
    "H": "object height as it rests (m)",
    "yaw_deg": "object turn in degrees",
    "target_half": "target half-width or radius (m; inner, for a container)",
    "target_height": "container wall height or surface thickness (m)",
    "is_container": "1 for a container, 0 for a flat surface",
    "is_round": "1 for a round target, 0 for square",
    "gripper_open": "widest gripper opening the checker allows, {gripper_open} m",
    "clearance": "fit clearance inside a container, {clearance} m",
    "wall": "container wall thickness the compiler builds, {wall} m",
    "min_start_gap": "smallest start gap the checker allows, {min_start_gap} m",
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
    "object_base_distance": "hypot(ox, oy), distance from the robot base",
    "target_base_distance": "hypot(tx, ty)",
    "object_bearing_deg": "degrees(atan2(oy, ox)), direction of the object seen from the robot base",
    "target_bearing_deg": "degrees(atan2(ty, tx))",
    "yaw_to_carry_deg": "acute angle (0 to 90) between the object's longer horizontal side and the carry direction",
}
NAMES = frozenset(BASIC) | frozenset(DERIVED)
FUNCS = {
    "min": min,
    "max": max,
    "abs": abs,
    "sqrt": math.sqrt,
    "hypot": math.hypot,
    "sin": math.sin,
    "cos": math.cos,
    "radians": math.radians,
    "degrees": math.degrees,
    "atan2": math.atan2,
}
FUNC_ARGS = {
    "min": (1, 8),
    "max": (1, 8),
    "abs": (1, 1),
    "sqrt": (1, 1),
    "hypot": (1, 8),
    "sin": (1, 1),
    "cos": (1, 1),
    "radians": (1, 1),
    "degrees": (1, 1),
    "atan2": (2, 2),
}
POSITION_NAMES = frozenset(
    {
        "ox",
        "oy",
        "tx",
        "ty",
        "object_radius",
        "target_radius",
        "carry_distance",
        "carry_bearing_deg",
        "start_gap",
        "object_base_distance",
        "target_base_distance",
        "object_bearing_deg",
        "target_bearing_deg",
        "yaw_to_carry_deg",
    }
)


def quantities(scene):
    """Every measure quantity of a scene given as the team's spec dict ({"object": ..., "target": ...})."""
    o, t = scene["object"], scene["target"]
    L, W, H = (float(v) for v in o["size_m"])
    ox, oy = (float(v) for v in o["xy_m"])
    tx, ty = (float(v) for v in t["xy_m"])
    yaw = float(o["yaw_rad"])
    c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
    q = dict(
        ox=ox,
        oy=oy,
        tx=tx,
        ty=ty,
        L=L,
        W=W,
        H=H,
        yaw_deg=math.degrees(yaw),
        target_half=float(t["half_m"]),
        target_height=float(t["height_m"]),
        is_container=1.0 if t["kind"] == "container" else 0.0,
        is_round=1.0 if t["footprint"] == "round" else 0.0,
        **CONST,
    )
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
    q["object_bearing_deg"], q["target_bearing_deg"] = (
        math.degrees(math.atan2(oy, ox)),
        math.degrees(math.atan2(ty, tx)),
    )
    axis = q["yaw_deg"] + (0.0 if L >= W else 90.0)
    q["yaw_to_carry_deg"] = abs((q["carry_bearing_deg"] - axis + 90.0) % 180.0 - 90.0)
    return q


class ExprError(ValueError):
    """An expression that is not plain arithmetic over the whitelisted names and functions."""


MAX_EXPR_CHARS, MAX_NODES = 400, 80
_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}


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
            value = float(node.value)  # floats only: a ** b overflows instead of building a huge integer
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
