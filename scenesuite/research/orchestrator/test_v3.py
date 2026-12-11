"""Unit checks for plan format 3 and the realiser. No model calls.

    cd sim-probes && python3 orchestrator/test_v3.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_suite as B  # noqa: E402
import plan_v3 as P  # noqa: E402
from scenespec.checker import check_output  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def rejects(text):
    try:
        P.compile_expr(text)
    except P.ExprError as error:
        return str(error)
    return None


def test_evaluator():
    q = P.quantities({"object": {"size_m": [0.18, 0.04, 0.02], "xy_m": [0.45, -0.18], "yaw_rad": 0.0},
                      "target": {"kind": "surface", "footprint": "round", "half_m": 0.125, "height_m": 0.02, "xy_m": [0.55, 0.12]}})
    good = {"carry_distance": math.hypot(0.1, 0.3), "-ox + 2*oy**2": -0.45 + 2 * 0.0324, "max(abs(ox-0.5)/0.2, abs(oy)/0.3)": 0.6,
            "degrees(atan2(ty-oy, tx-ox))": math.degrees(math.atan2(0.3, 0.1)), "hypot(L, W)/2 - sqrt(L**2 + W**2)/2": 0.0,
            "sin(radians(30)) + cos(0) + min(1, 2, 3)": 2.5, "+3 - -2": 5.0, "target_half - clearance*is_container - object_reach": 0.125 - math.hypot(0.18, 0.04) / 2}
    for text, want in good.items():
        try:
            got = P.compile_expr(text)[0](q)
            check(f"evaluator accepts {text!r}", abs(got - want) < 1e-9, f"{got} != {want}")
        except Exception as error:  # noqa: BLE001
            check(f"evaluator accepts {text!r}", False, repr(error))
    check("ready-made carry bearing matches", abs(q["carry_bearing_deg"] - math.degrees(math.atan2(0.3, 0.1))) < 1e-9)
    check("ready-made object_radius matches", abs(q["object_radius"] - 0.6) < 1e-9)
    bad = {"ox.real": "attribute", "().__class__": "attribute", "__import__('os')": "function", "eval('1')": "function", "open('x')": "function",
           "pow(2, 3)": "function", "math.sqrt(4)": "attribute", "foo + 1": "unknown name", "x": "unknown name", "__builtins__": "unknown name",
           "ox if oy else tx": "not arithmetic", "ox > oy": "not arithmetic", "[ox, oy]": "not arithmetic", "lambda: 1": "not arithmetic",
           "ox and oy": "not arithmetic", "'abc'": "not a number", "True + 1": "not a number", "ox // 2": "not allowed", "ox % 2": "not allowed",
           "not ox": "not allowed", "max(*[1])": "not arithmetic", "abs(x=1)": "keyword", "ox +": "parse", "": "empty", "sqrt(1, 2)": "arguments",
           "(lambda: 0)()": "plain function", "ox; import os": "parse", "1" * 500: "longer"}
    for text, why in bad.items():
        reason = rejects(text)
        check(f"evaluator rejects {text[:30]!r} ({why})", reason is not None and why.split()[0] in reason, str(reason))
    run = P.compile_expr("1 / (ox - ox)")[0]
    try:
        run(q)
        check("division by zero raises", False)
    except ArithmeticError:
        check("division by zero raises", True)
    try:
        P.compile_expr("10 ** 10 ** 10")[0](q)
        check("huge power raises instead of hanging", False)
    except ArithmeticError:
        check("huge power raises instead of hanging", True)
    try:
        P.compile_expr("(0 - 1) ** 0.5")[0](q)
        check("complex result raises", False)
    except ArithmeticError:
        check("complex result raises", True)


def small_plan():
    na = [{"factor": c, "why": "not in this test"} for c in P.CHECKLIST if c not in ("object_position", "target_position", "carry", "object_rotation", "object_size", "friction")]
    return {"factors": [
        {"name": "obj_pos", "family": "standard", "covers": ["object_position"], "measure": "object_radius",
         "levels": [{"label": "central", "low": 0.0, "high": 0.4}, {"label": "middle", "low": 0.4, "high": 0.7}, {"label": "edge", "low": 0.7, "high": 1.0}], "default_level": 0},
        {"name": "tgt_pos", "family": "standard", "covers": ["target_position"], "measure": "target_radius",
         "levels": [{"label": "central", "low": 0.0, "high": 0.5}, {"label": "edge", "low": 0.7, "high": 1.0}], "default_level": 0},
        {"name": "carry_len", "family": "standard", "covers": ["carry"], "measure": "carry_distance",
         "levels": [{"label": "short", "low": 0.1, "high": 0.2}, {"label": "medium", "low": 0.2, "high": 0.3}, {"label": "long", "low": 0.3, "high": 0.5}], "default_level": 1},
        {"name": "yaw", "family": "standard", "covers": ["object_rotation"], "sets": "object_yaw_deg",
         "levels": [{"label": "straight", "low": -10, "high": 10}, {"label": "turned", "low": 40, "high": 80, "both_signs": True}], "default_level": 0},
        {"name": "size", "family": "standard", "covers": ["object_size"], "sets": "object_size_scale",
         "levels": [{"label": "small", "low": 0.85, "high": 0.95}, {"label": "as written", "low": 0.95, "high": 1.05}, {"label": "large", "low": 1.05, "high": 1.15}], "default_level": 1},
        {"name": "fric", "family": "standard", "covers": ["friction"], "sets": "friction_table",
         "levels": [{"label": "grippy", "low": 0.6, "high": 0.9}, {"label": "slippery", "low": 0.1, "high": 0.3}], "default_level": 0},
        {"name": "rim_above", "family": "task_specific", "covers": ["task_specific"], "measure": "H - target_height",
         "levels": [{"label": "sticks out", "low": 0.02, "high": 0.1}, {"label": "barely", "low": -0.05, "high": 0.02}], "default_level": 0}],
        "not_applicable": na}


def test_validator():
    errors, _ = P.validate(small_plan())
    check("validator accepts the small plan", not errors, str(errors))
    cases = {
        "unusable level": lambda p: p["factors"][0]["levels"].__setitem__(1, {"label": "x", "low": "a", "high": 1}),
        "reversed level": lambda p: p["factors"][0]["levels"].__setitem__(1, {"label": "x", "low": 0.9, "high": 0.1}),
        "zero-width measure level": lambda p: p["factors"][0]["levels"].__setitem__(1, {"label": "x", "low": 0.5, "high": 0.5}),
        "one level": lambda p: p["factors"][0].__setitem__("levels", [{"label": "x", "low": 0, "high": 1}]),
        "out-of-range default": lambda p: p["factors"][0].__setitem__("default_level", 3),
        "negative default": lambda p: p["factors"][0].__setitem__("default_level", -1),
        "boolean default": lambda p: p["factors"][0].__setitem__("default_level", True),
        "both sets and measure": lambda p: p["factors"][0].__setitem__("sets", "object_yaw_deg"),
        "neither sets nor measure": lambda p: p["factors"][0].pop("measure"),
        "unknown parameter": lambda p: p["factors"][3].__setitem__("sets", "object_colour"),
        "yaw out of limits": lambda p: p["factors"][3]["levels"].__setitem__(1, {"label": "x", "low": 40, "high": 120}),
        "bad stance value": lambda p: p["factors"].append({"name": "st", "family": "standard", "covers": ["object_stance"], "sets": "object_stance",
                                                           "levels": [{"label": "a", "values": ["as_written"]}, {"label": "b", "values": ["sideways"]}], "default_level": 0}),
        "same parameter twice": lambda p: p["factors"].append(dict(p["factors"][3], name="yaw2")),
        "expression does not parse": lambda p: p["factors"][0].__setitem__("measure", "ox +* 2"),
        "expression unknown name": lambda p: p["factors"][0].__setitem__("measure", "workspace_radius"),
        "expression attribute": lambda p: p["factors"][0].__setitem__("measure", "ox.__class__"),
        "duplicate name": lambda p: p["factors"][1].__setitem__("name", "obj_pos"),
        "checklist item uncovered": lambda p: p.__setitem__("not_applicable", p["not_applicable"][1:]),
        "unknown covers id": lambda p: p["factors"][0].__setitem__("covers", ["position"]),
        "both_signs on a scale": lambda p: p["factors"][4]["levels"][0].__setitem__("both_signs", True),
    }
    for name, edit in cases.items():
        plan = small_plan()
        edit(plan)
        errors, _ = P.validate(plan)
        check(f"validator rejects: {name}", bool(errors), "accepted")
    plan = small_plan()
    plan["factors"][0]["measure"] = "workspace_radius"
    errors, _ = P.validate(plan)
    check("validator reason names the unknown name", any("workspace_radius" in e and "unknown name" in e for e in errors), str(errors))


def test_builder():
    task, base, base_text = P.load_task(P.TASKS["marker_in_mug"])
    task["key"] = "unit"
    sizes = P.load_sizes()
    plan = small_plan()
    builder = B.Builder(plan, task, base, sizes, max_draws=3000)
    check("base scene passes the team's checker", check_output(base_text, builder.contract, sizes)["passed"])
    cases = B.make_cases(plan["factors"], n_sweep=60, n_combined=20)
    records = [builder.build(c) for c in cases]
    again = [builder.build(c) for c in cases[:10]]
    check("rerun gives identical cases", [json.dumps(r, sort_keys=True) for r in records[:10]] == [json.dumps(r, sort_keys=True) for r in again])
    built = [r for r in records if r["status"] == "built"]
    check("most small-plan cases build", len(built) >= 0.7 * len(records), f"{len(built)}/{len(records)}")
    fdict = {f["name"]: f for f in plan["factors"]}
    in_range, passes, only_swept = True, True, True
    for r in built:
        q = P.quantities(json.loads(r["spec"]))
        for f in plan["factors"]:
            level = f["levels"][r["levels"][f["name"]]]
            if f.get("measure"):
                v = P.compile_expr(f["measure"])[0](q)
                in_range &= level["low"] <= v <= level["high"]
            elif f["sets"] == "object_yaw_deg":
                v = abs(q["yaw_deg"]) if level.get("both_signs") else q["yaw_deg"]
                in_range &= level["low"] - 0.06 <= v <= level["high"] + 0.06
            elif f["sets"] == "friction_table":
                in_range &= level["low"] <= r["drawn"]["friction_table"] <= level["high"]
        passes &= check_output(r["spec"], builder.contract, sizes)["passed"]
        if r["mode"] == "sweep":
            only_swept &= all(r["levels"][n] == fdict[n]["default_level"] for n in fdict if n != r["varied"])
    check("built scenes: measured values and drawn parameters inside the requested levels", in_range)
    check("built scenes pass the team's checker (stages 1 and 2)", passes)
    check("sweep cases move only the swept factor off its default", only_swept)
    sizes_ok = all(abs(sorted(json.loads(r["spec"])["object"]["size_m"])[2] / 0.13 - r["drawn"]["object_size_scale"]) < 0.002 for r in built)
    check("object size follows the drawn multiplier", sizes_ok)
    # an impossible level is marked infeasible with its factor as the blocker
    plan2 = small_plan()
    plan2["factors"][2]["levels"][0] = {"label": "impossible", "low": 0.0, "high": 0.01}
    b2 = B.Builder(plan2, task, base, sizes, max_draws=500)
    r = b2.build(dict(id="x", mode="sweep", varied="carry_len", levels={f["name"]: (0 if f["name"] == "carry_len" else f["default_level"]) for f in plan2["factors"]}))
    check("impossible carry level is infeasible, blocked by carry_len", r["status"] == "infeasible" and r["blocker"] == "carry_len", str(r.get("blocker")))
    plan3 = small_plan()
    plan3["factors"][4]["levels"][2] = {"label": "huge", "low": 2.0, "high": 3.0}
    b3 = B.Builder(plan3, task, base, sizes, max_draws=500)
    r = b3.build(dict(id="y", mode="sweep", varied="size", levels={f["name"]: (2 if f["name"] == "size" else f["default_level"]) for f in plan3["factors"]}))
    check("multiplier outside the reviewed size range is infeasible", r["status"] == "infeasible" and r["blocker"].startswith("size:"), str(r.get("blocker")))
    flat = B.apply_params(base, {"object_stance": "flat"})
    check("flat stance lays the marker down", flat["object"]["size_m"] == [0.13, 0.015, 0.015], str(flat["object"]["size_m"]))
    check("on_end stance stands it up", B.apply_params(base, {"object_stance": "on_end"})["object"]["size_m"] == [0.015, 0.015, 0.13])


if __name__ == "__main__":
    test_evaluator()
    test_validator()
    test_builder()
    print(f"\n{len(FAILED)} failed" + (f": {FAILED}" if FAILED else ""))
    sys.exit(1 if FAILED else 0)
