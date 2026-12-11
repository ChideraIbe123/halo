"""An independent check of a built suite, by a second implementation.

It recomputes every measure from the written scene with its own quantity code and its own tree-walking interpreter
(neither is the builder's), checks every drawn setting against its level and against the runner's setting names, and
runs the team's checker functions on every scene. A problem here is a bug in the builder, not in a policy.
"""

import ast
import hashlib
import math

from scenespec.checker import check_output
from scenespec.geometry import FIT_CLEARANCE_M, GRIPPER_MAX_WIDTH_M, START_GAP_M, WALL_M, Contract, check_geometry
from scenespec.spec import X_M, Y_M, parse_spec

from scenesuite.build import RUNNER_SEED
from scenesuite.tasks import load_sizes

RUNNER_NAMES = {
    "obs_noise_m",
    "obs_bias_m",
    "obs_bias_deg",
    "obs_dropout",
    "obs_delay_frames",
    "friction_table_scale",
    "friction_finger_scale",
    "object_mass_scale",
    "grip_force_scale",
    "action_noise_m",
    "action_delay_frames",
    "calibration_offset_m",
    "calibration_deg",
    "nudge_slide_m",
    "nudge_deg",
    "nudge_frame",
}
NORMAL = {"friction_table_scale": 1.0, "friction_finger_scale": 1.0, "object_mass_scale": 1.0, "grip_force_scale": 1.0}
PAIRED = {
    "obs_bias_m": ("obs_bias_deg",),
    "calibration_offset_m": ("calibration_deg",),
    "nudge_slide_m": ("nudge_deg", "nudge_frame"),
}
SIZE_CHECKS = ("object_size_plausible", "target_size_plausible")  # as in scenespec/policy/layout.py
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


def scene_values(spec):
    """Every measure quantity, from a parsed SceneSpec (the team's dataclass), computed afresh."""
    o, t = spec.object, spec.target
    L, W, H = o.size_m
    (ox, oy), (tx, ty) = o.xy_m, t.xy_m
    dx, dy = tx - ox, ty - oy
    cont, rnd = t.kind == "container", t.footprint == "round"
    hx = 0.5 * (L * abs(math.cos(o.yaw_rad)) + W * abs(math.sin(o.yaw_rad)))
    hy = 0.5 * (L * abs(math.sin(o.yaw_rad)) + W * abs(math.cos(o.yaw_rad)))
    reach = 0.5 * math.sqrt(L * L + W * W)
    dist = math.sqrt(dx * dx + dy * dy)
    bearing = math.atan2(dy, dx) * 180 / math.pi
    centre_x, half_x, half_y = (X_M[0] + X_M[1]) / 2, (X_M[1] - X_M[0]) / 2, (Y_M[1] - Y_M[0]) / 2
    long_axis = o.yaw_rad * 180 / math.pi + (90.0 if W > L else 0.0)
    rel = (bearing - long_axis) % 180.0
    return dict(
        ox=ox,
        oy=oy,
        tx=tx,
        ty=ty,
        L=L,
        W=W,
        H=H,
        yaw_deg=o.yaw_rad * 180 / math.pi,
        target_half=t.half_m,
        target_height=t.height_m,
        is_container=float(cont),
        is_round=float(rnd),
        gripper_open=GRIPPER_MAX_WIDTH_M,
        clearance=FIT_CLEARANCE_M,
        wall=WALL_M,
        min_start_gap=START_GAP_M,
        object_radius=max(abs(ox - centre_x) / half_x, abs(oy) / half_y),
        target_radius=max(abs(tx - centre_x) / half_x, abs(ty) / half_y),
        carry_distance=dist,
        carry_bearing_deg=bearing,
        object_half_x=hx,
        object_half_y=hy,
        object_reach=reach,
        object_long=max(L, W, H),
        start_gap=dist - reach - (t.half_m + (WALL_M if cont else 0.0)) * (1.0 if rnd else math.sqrt(2.0)),
        fit_margin=t.half_m - (FIT_CLEARANCE_M if cont else 0.0) - (reach if rnd else max(hx, hy)),
        grasp_slack=GRIPPER_MAX_WIDTH_M - W,
        object_base_distance=math.sqrt(ox * ox + oy * oy),
        target_base_distance=math.sqrt(tx * tx + ty * ty),
        object_bearing_deg=math.atan2(oy, ox) * 180 / math.pi,
        target_bearing_deg=math.atan2(ty, tx) * 180 / math.pi,
        yaw_to_carry_deg=min(rel, 180.0 - rel),
    )


def interpret(node, env):
    """Walk the expression tree directly; anything but arithmetic, whitelisted names and functions raises."""
    if isinstance(node, ast.Expression):
        return interpret(node.body, env)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
        v = interpret(node.operand, env)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow):
        a, b = interpret(node.left, env), interpret(node.right, env)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        return a**b
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS and not node.keywords:
        return FUNCS[node.func.id](*[interpret(a, env) for a in node.args])
    raise ValueError(f"not allowed: {ast.dump(node)[:80]}")


def evaluate(text, env):
    return interpret(ast.parse(text.strip(), mode="eval"), env)


def _names_of(f):
    return [f["sets"]] if isinstance(f["sets"], str) else list(f["sets"])


def _ranges_of(f, level):
    if isinstance(f["sets"], str):
        return {f["sets"]: (level["low"], level["high"])}
    return {k: tuple(v) for k, v in level["ranges"].items()}


def _usable(sizes, name):
    ref = sizes["objects"].get(name)
    return ref is not None and any(v is not None for v in ref["low"] + ref["high"])


def _library_size(entry, relation):
    ranks = entry.get("rest_ranks_by_relation", {}).get(relation, entry["rest_ranks"])
    return [entry["median_sorted_m"][r] for r in ranks]


def check_suite(task_key, saved, suite_plan, records, scenes, library):
    """A list of problems (empty when the suite is as its plan says) for a built suite."""
    task, base = saved["task"], saved["base_scene"]
    c = task["contract"]
    original, sizes = c["object_name"], load_sizes()
    factors = {f["name"]: f for f in suite_plan["factors"]}
    built = [r for r in records if r["status"] == "built"]
    problems = []
    for r in built:
        cid, spec, name, sim = r["case_id"], parse_spec(r["spec"]), r["object"], r["sim"]
        env = scene_values(spec)
        if set(sim) - RUNNER_NAMES - {"seed"}:
            problems.append(f"{cid}: settings the runner does not know {sorted(set(sim) - RUNNER_NAMES - {'seed'})}")
        if sim.get("seed") != int(hashlib.sha256(f"{RUNNER_SEED}:{task_key}:{cid}".encode()).hexdigest()[:8], 16):
            problems.append(f"{cid}: seed does not match the case")
        for size, partners in PAIRED.items():
            for p in partners:
                if (sim.get(size, 0) > 0) != (p in sim):
                    problems.append(f"{cid}: {p} present={p in sim} but {size}={sim.get(size)}")
        if "nudge_frame" in sim and not (isinstance(sim["nudge_frame"], int) and 3 <= sim["nudge_frame"] <= 12):
            problems.append(f"{cid}: nudge_frame {sim['nudge_frame']}")
        for d in ("obs_bias_deg", "calibration_deg", "nudge_deg"):
            if d in sim and not -180 <= sim[d] <= 180:
                problems.append(f"{cid}: {d} {sim[d]}")
        for k in ("obs_delay_frames", "action_delay_frames"):
            if k in sim and not isinstance(sim[k], int):
                problems.append(f"{cid}: {k} is not a whole number")
        set_by_factor = set()
        for fname, f in factors.items():
            k = r["levels"][fname]
            level, at_default = f["levels"][k], k == f["default_level"]
            if f.get("measure"):
                v = evaluate(f["measure"], env)
                if not level["low"] <= v <= level["high"]:
                    problems.append(f"{cid}: measure {fname}={v:.5f} outside [{level['low']}, {level['high']}]")
                if abs(v - r["measured"][fname]) > 1e-5:
                    problems.append(f"{cid}: measure {fname} recomputed {v:.6f} != recorded {r['measured'][fname]}")
                continue
            if f["sets"] == "object_variant":
                if at_default and name != original:
                    problems.append(f"{cid}: default object level but object {name}")
                if not at_default and name not in level["objects"]:
                    problems.append(f"{cid}: object {name} is not in its level")
                continue
            if f["sets"] == "object_stance":
                if r["drawn"].get("object_stance") not in level["values"]:
                    problems.append(f"{cid}: stance {r['drawn'].get('object_stance')} not in {level['values']}")
                continue
            for s, (lo, hi) in _ranges_of(f, level).items():
                if s in RUNNER_NAMES:
                    set_by_factor.add(s)
                    if at_default:
                        if s in sim:
                            problems.append(f"{cid}: {s} written at its factor's default level")
                        continue
                    v = sim.get(s, NORMAL.get(s, 0.0))
                else:
                    v = r["drawn"].get(s)
                    if s == "object_yaw_deg":
                        if abs(env["yaw_deg"] - v) > 0.06:
                            problems.append(f"{cid}: written yaw {env['yaw_deg']:.3f} != drawn {v}")
                        v = abs(v) if level.get("both_signs") else v
                if v is None or not lo - 1e-9 <= v <= hi + 1e-9:
                    problems.append(f"{cid}: {s}={v} outside [{lo}, {hi}]")
        for s in sim:
            if (
                s != "seed"
                and s not in set_by_factor
                and not any(s in ps and sz in set_by_factor for sz, ps in PAIRED.items())
            ):
                problems.append(f"{cid}: {s} written but set by no factor")
        # sizes follow the case's object (the library's median or the base scene), the stance and the multipliers
        src = base["object"]["size_m"] if name == original else _library_size(library["objects"][name], c["relation"])
        want = [x * r["drawn"].get("object_size_scale", 1.0) for x in sorted(src)]
        want[2] *= r["drawn"].get("object_length_scale", 1.0)
        if any(abs(a - b) > 6e-5 for a, b in zip(sorted(spec.object.size_m), sorted(want), strict=True)):
            problems.append(f"{cid}: sizes {spec.object.size_m} do not follow {name} {src} and the multipliers")
        lx, ly, lz = spec.object.size_m
        if r["stance"] == "flat" and not lz <= ly <= lx:
            problems.append(f"{cid}: flat stance but sizes {spec.object.size_m}")
        if r["stance"] == "on_end" and not lz >= max(lx, ly):
            problems.append(f"{cid}: on_end stance but sizes {spec.object.size_m}")
        for p, field, b in (
            ("target_size_scale", spec.target.half_m, base["target"]["half_m"]),
            ("target_height_scale", spec.target.height_m, base["target"]["height_m"]),
        ):
            if abs(field - b * r["drawn"].get(p, 1.0)) > 6e-5:
                problems.append(f"{cid}: {p} not applied")
        if (spec.target.kind, spec.target.footprint) != (base["target"]["kind"], base["target"]["footprint"]):
            problems.append(f"{cid}: target kind or footprint changed")
        # the team's checker, with the size reference of the case's object when one exists
        contract = Contract(
            c["object"] if name == original else name, c["target"], c["relation"], name, c["target_name"]
        )
        if _usable(sizes, name):
            report = check_output(r["spec"], contract, sizes)
            if not (report["stage1"] and report["stage2"] and report["passed"]):
                problems.append(f"{cid}: the team's checker fails: {report['reason']}")
        else:
            geo = check_geometry(spec, contract, sizes)
            if (
                not all(v is True for k, v in geo.items() if k != "object_size_plausible")
                or geo["object_size_plausible"] is not None
            ):
                problems.append(f"{cid}: geometry without an object reference fails: {geo}")
        geo = check_geometry(
            spec, Contract("object", "target", c["relation"], "object", "target"), {"objects": {}, "targets": {}}
        )
        if not all(v is True for k, v in geo.items() if k not in SIZE_CHECKS):
            problems.append(f"{cid}: reference-free layout check fails: {geo}")
        # a case changes only what it says
        moved = {n for n, f in factors.items() if r["levels"][n] != f["default_level"]}
        said = set(r["pair"]) if r["mode"] == "pair" else ({r["varied"]} if r["mode"] == "sweep" else set())
        if moved != said:
            problems.append(f"{cid}: factors off their default {sorted(moved)}, the case says {sorted(said)}")
        allowed = set()
        for n in said:
            if factors[n].get("sets"):
                for s in _names_of(factors[n]):
                    allowed |= {s, *PAIRED.get(s, ())}
        if set(sim) - {"seed"} - allowed:
            problems.append(f"{cid}: writes settings of other factors {sorted(set(sim) - {'seed'} - allowed)}")
        if name != original and not any(factors[n].get("sets") == "object_variant" for n in said):
            problems.append(f"{cid}: the object changed without the object factor")
    ids = {f"{task_key}-{r['case_id']}": r for r in built}
    if len(scenes) != len(built) or any(
        s["id"] not in ids
        or s["spec"] != ids[s["id"]]["spec"]
        or s["sim"] != ids[s["id"]]["sim"]
        or s["relation"] != c["relation"]
        or set(s) != {"id", "spec", "relation", "sim"}
        for s in scenes
    ):
        problems.append("the scenes lines do not match the built cases")
    return problems
