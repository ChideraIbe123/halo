"""Independent check of a built v3 suite. Recomputes every quantity from the written scene with its own code (it
does not call plan_v3.quantities or plan_v3.compile_expr), evaluates the plan's expressions with its own tree-walking
interpreter over the parsed `ast`, and runs the team's own checker functions on every scene.

    cd sim-probes && python3 orchestrator/verify_v3.py

Prints one line per check and adds a "verification" block to results/summary_v3.json.
"""
import ast
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private")
sys.path.insert(0, str(TEAM))
from scenespec.checker import check_output  # noqa: E402
from scenespec.geometry import FIT_CLEARANCE_M, GRIPPER_MAX_WIDTH_M, START_GAP_M, WALL_M, Contract, check_geometry  # noqa: E402
from scenespec.spec import X_M, Y_M, parse_spec  # noqa: E402

SIZE_CHECKS = ("object_size_plausible", "target_size_plausible")      # as in scenespec/policy/layout.py
FUNCS = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "hypot": math.hypot, "sin": math.sin, "cos": math.cos,
         "radians": math.radians, "degrees": math.degrees, "atan2": math.atan2}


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
    return dict(ox=ox, oy=oy, tx=tx, ty=ty, L=L, W=W, H=H, yaw_deg=o.yaw_rad * 180 / math.pi, target_half=t.half_m, target_height=t.height_m,
                is_container=float(cont), is_round=float(rnd), gripper_open=GRIPPER_MAX_WIDTH_M, clearance=FIT_CLEARANCE_M, wall=WALL_M, min_start_gap=START_GAP_M,
                object_radius=max(abs(ox - centre_x) / half_x, abs(oy) / half_y), target_radius=max(abs(tx - centre_x) / half_x, abs(ty) / half_y),
                carry_distance=dist, carry_bearing_deg=bearing, object_half_x=hx, object_half_y=hy, object_reach=reach, object_long=max(L, W, H),
                start_gap=dist - reach - (t.half_m + (WALL_M if cont else 0.0)) * (1.0 if rnd else math.sqrt(2.0)),
                fit_margin=t.half_m - (FIT_CLEARANCE_M if cont else 0.0) - (reach if rnd else max(hx, hy)), grasp_slack=GRIPPER_MAX_WIDTH_M - W,
                object_base_distance=math.sqrt(ox * ox + oy * oy), target_base_distance=math.sqrt(tx * tx + ty * ty),
                object_bearing_deg=math.atan2(oy, ox) * 180 / math.pi, target_bearing_deg=math.atan2(ty, tx) * 180 / math.pi,
                yaw_to_carry_deg=min(rel, 180.0 - rel))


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
        return a ** b
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS and not node.keywords:
        return FUNCS[node.func.id](*[interpret(a, env) for a in node.args])
    raise ValueError(f"not allowed: {ast.dump(node)[:80]}")


def evaluate(text, env):
    return interpret(ast.parse(text.strip(), mode="eval"), env)


def verify_task(key, summary):
    saved = json.loads((HERE / "results" / f"plan_v3_{key}.json").read_text())
    plan, task = saved["plan"], summary[key]["task"]
    c = task["contract"]
    contract = Contract(c["object"], c["target"], c["relation"], c["object_name"], c["target_name"])
    sizes = json.loads((TEAM / "scenespec" / "data" / "sizes_v3_names_reviewed.json").read_text())
    base = summary[key]["base_scene"]
    records = [json.loads(line) for line in (HERE / "results" / f"suite_v3_{key}.jsonl").read_text().splitlines()]
    scenes = [json.loads(line) for line in (HERE / "results" / f"scenes_v3_{key}.jsonl").read_text().splitlines()]
    factors = {f["name"]: f for f in plan["factors"]}
    built = [r for r in records if r["status"] == "built"]
    problems = []
    base_text = json.dumps(base)
    base_ok = check_output(base_text, contract, sizes)["passed"]
    for r in built:
        spec = parse_spec(r["spec"])
        env = scene_values(spec)
        for name, f in factors.items():
            level = f["levels"][r["levels"][name]]
            if f.get("measure"):
                v = evaluate(f["measure"], env)
                if not level["low"] <= v <= level["high"]:
                    problems.append(f"{r['case_id']}: measure {name}={v:.5f} outside [{level['low']}, {level['high']}]")
                if abs(v - r["measured"][name]) > 1e-5:
                    problems.append(f"{r['case_id']}: measure {name} recomputed {v:.6f} != recorded {r['measured'][name]}")
                continue
            p = f["sets"]
            if "values" in level:
                if r["drawn"].get(p) not in level["values"]:
                    problems.append(f"{r['case_id']}: {p}={r['drawn'].get(p)} not in {level['values']}")
                continue
            v = r["drawn"][p]
            if p == "object_yaw_deg":
                v = abs(v) if level.get("both_signs") else v
                written = math.degrees(spec.object.yaw_rad)
                if abs(written - r["drawn"][p]) > 0.06:
                    problems.append(f"{r['case_id']}: written yaw {written:.3f} != drawn {r['drawn'][p]}")
            if not level["low"] - 1e-9 <= v <= level["high"] + 1e-9:
                problems.append(f"{r['case_id']}: {p}={v} outside [{level['low']}, {level['high']}]")
        # the written sizes follow stance and multipliers from the base
        stance = r["drawn"].get("object_stance", "as_written")
        bs = sorted(base["object"]["size_m"])
        want = [x * r["drawn"].get("object_size_scale", 1.0) for x in bs]
        want[2] *= r["drawn"].get("object_length_scale", 1.0)
        if any(abs(a - b) > 6e-5 for a, b in zip(sorted(spec.object.size_m), sorted(want))):
            problems.append(f"{r['case_id']}: sizes {spec.object.size_m} do not follow the multipliers {want}")
        lx, ly, lz = spec.object.size_m
        if stance == "flat" and not (lz <= ly <= lx):
            problems.append(f"{r['case_id']}: flat stance but sizes {spec.object.size_m}")
        if stance == "on_end" and not (lz >= max(lx, ly)):
            problems.append(f"{r['case_id']}: on_end stance but sizes {spec.object.size_m}")
        for p, field, b in (("target_size_scale", spec.target.half_m, base["target"]["half_m"]), ("target_height_scale", spec.target.height_m, base["target"]["height_m"])):
            if abs(field - b * r["drawn"].get(p, 1.0)) > 6e-5:
                problems.append(f"{r['case_id']}: {p} not applied")
        if (spec.target.kind, spec.target.footprint) != (base["target"]["kind"], base["target"]["footprint"]):
            problems.append(f"{r['case_id']}: target kind or footprint changed")
        report = check_output(r["spec"], contract, sizes)
        if not (report["stage1"] and report["stage2"] and report["passed"]):
            problems.append(f"{r['case_id']}: team checker fails: {report['reason']}")
        geo = check_geometry(spec, Contract("object", "target", c["relation"], "object", "target"), {"objects": {}, "targets": {}})
        if not all(v is True for k, v in geo.items() if k not in SIZE_CHECKS):
            problems.append(f"{r['case_id']}: layout.py-style reference-free check fails: {geo}")
        if r["mode"] == "sweep" and any(r["levels"][n] != f["default_level"] for n, f in factors.items() if n != r["varied"]):
            problems.append(f"{r['case_id']}: sweep moves a factor other than {r['varied']} off its default")
    ids = {f"{key}-{r['case_id']}": r for r in built}
    if len(scenes) != len(built) or any(s["id"] not in ids or s["spec"] != ids[s["id"]]["spec"] or s["relation"] != c["relation"] or set(s) != {"id", "spec", "relation"} for s in scenes):
        problems.append("scenes file does not match the built cases")
    # determinism: rebuild a random sample of cases and compare to the file
    sys.path.insert(0, str(HERE))
    import build_suite as B  # noqa: PLC0415
    import plan_v3 as P  # noqa: PLC0415

    t, b, _ = P.load_task(task["id"])
    t["key"] = key
    builder = B.Builder(plan, t, b, P.load_sizes())
    cases = {cc["id"]: cc for cc in B.make_cases(plan["factors"])}
    sample = random.Random(7).sample(records, 25)
    same = sum(json.dumps(builder.build(cases[r["case_id"]]), sort_keys=True) == json.dumps(r, sort_keys=True) for r in sample)
    if same != len(sample):
        problems.append(f"rebuild matched only {same}/{len(sample)} sampled cases")
    return dict(built_checked=len(built), base_passes=base_ok, scenes_lines=len(scenes), rebuild_matches=f"{same}/{len(sample)}", problems=problems[:50], problem_count=len(problems))


def main():
    path = HERE / "results" / "summary_v3.json"
    summary = json.loads(path.read_text())
    keys = [k for k in summary if k != "gemma_dev_spread" and k != "verification"]
    out = {k: verify_task(k, summary) for k in keys}
    for k, v in out.items():
        print(k, {x: y for x, y in v.items() if x != "problems"})
        for p in v["problems"][:20]:
            print("   ", p)
    summary["verification"] = out
    path.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
