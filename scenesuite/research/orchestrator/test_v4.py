"""Unit checks for plan format 4, the object library list and the v4 realiser. No model calls.

    cd sim-probes && python3 orchestrator/test_v4.py
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_suite_v4 as B4  # noqa: E402
import plan_v4 as P  # noqa: E402
from scenespec.checker import check_output  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


CTX = P.context_for(P.TASKS["marker_in_mug"])
ORIGINAL = CTX["contract"]["object_name"]


def small_plan():
    return {"factors": [
        {"name": "dim_light", "family": "sees_badly", "real_world_cause": "dim room", "how_it_shows": "position jitter and stale frames",
         "sets": ["obs_noise_m", "obs_dropout"], "levels": [{"label": "clear", "ranges": {"obs_noise_m": [0, 0], "obs_dropout": [0, 0]}},
                                                            {"label": "dim", "ranges": {"obs_noise_m": [0.002, 0.005], "obs_dropout": [0.1, 0.3]}}], "default_level": 0},
        {"name": "bumped_camera", "family": "sees_badly", "real_world_cause": "camera knocked", "how_it_shows": "constant offset",
         "sets": "obs_bias_m", "levels": [{"label": "none", "low": 0, "high": 0}, {"label": "1-2 cm", "low": 0.01, "high": 0.02}], "default_level": 0},
        {"name": "slick_table", "family": "world_differs", "real_world_cause": "polished table", "how_it_shows": "object slides when touched",
         "sets": "friction_table_scale", "levels": [{"label": "normal", "low": 1.0, "high": 1.0}, {"label": "slick", "low": 0.05, "high": 0.2}], "default_level": 0},
        {"name": "lag", "family": "robot_off", "real_world_cause": "busy controller", "how_it_shows": "commands arrive late",
         "sets": "action_delay_frames", "levels": [{"label": "none", "low": 0, "high": 0}, {"label": "2-4", "low": 2, "high": 4}], "default_level": 0},
        {"name": "bump", "family": "changes_mid_task", "real_world_cause": "a person bumps the object", "how_it_shows": "object position jumps",
         "sets": "nudge_slide_m", "levels": [{"label": "none", "low": 0, "high": 0}, {"label": "3-6 cm", "low": 0.03, "high": 0.06}], "default_level": 0},
        {"name": "obj_pos", "family": "scene_unexpected", "real_world_cause": "object left anywhere", "how_it_shows": "object position",
         "measure": "object_radius", "levels": [{"label": "anywhere", "low": 0.0, "high": 1.0}, {"label": "edge", "low": 0.7, "high": 1.0}], "default_level": 0},
        {"name": "carry", "family": "scene_unexpected", "real_world_cause": "mug far away", "how_it_shows": "carry distance",
         "measure": "carry_distance", "levels": [{"label": "any", "low": 0.08, "high": 0.8}, {"label": "long", "low": 0.4, "high": 0.8}], "default_level": 0},
        {"name": "size", "family": "scene_unexpected", "real_world_cause": "different make", "how_it_shows": "sizes", "sets": "object_size_scale",
         "levels": [{"label": "as written", "low": 0.95, "high": 1.05}, {"label": "small", "low": 0.85, "high": 0.9}], "default_level": 0},
        {"name": "above_rim", "family": "task_specific", "real_world_cause": "object hidden in the mug", "how_it_shows": "H vs rim",
         "measure": "H - target_height", "levels": [{"label": "any", "low": -0.3, "high": 0.3}, {"label": "sticks out", "low": 0.02, "high": 0.3}], "default_level": 0},
        {"name": "other_objects", "family": "object_differs", "real_world_cause": "someone hands over another object", "how_it_shows": "sizes change",
         "sets": "object_variant", "levels": [{"label": "original", "objects": [ORIGINAL]}, {"label": "similar", "objects": ["pen", "crayon"]},
                                              {"label": "thin or flat", "objects": ["key", "coin sinker"]}, {"label": "too big", "objects": ["bottle"]}], "default_level": 0}],
        "not_applicable": []}


def validate(plan, context=False):
    return P.validate(plan, offered=CTX["offered"], original=ORIGINAL, context=CTX if context else None)


def test_validator():
    errors, _, warnings = validate(small_plan(), context=True)
    check("validator accepts the small plan (with variant checks)", not errors, str(errors))
    check("variant check warns that the bottle fits the mug in no stance", any("'bottle'" in w and "fits" in w for w in warnings), str(warnings))
    f = lambda p, n: next(x for x in p["factors"] if x["name"] == n)  # noqa: E731
    cases = {
        "unknown setting name": lambda p: f(p, "lag").__setitem__("sets", "action_lag_frames"),
        "v3 setting name no longer allowed": lambda p: f(p, "lag").__setitem__("sets", "state_noise_m"),
        "unknown name inside ranges": lambda p: f(p, "dim_light")["levels"][1]["ranges"].__setitem__("obs_glare", [0, 1]),
        "scale default without 1.0": lambda p: f(p, "slick_table")["levels"][0].update(low=0.5, high=0.9),
        "geometry scale default without 1.0": lambda p: f(p, "size")["levels"][0].update(low=0.8, high=0.9),
        "error default without 0": lambda p: f(p, "bumped_camera")["levels"][0].update(low=0.005, high=0.01),
        "error default without 0 in a list factor": lambda p: f(p, "dim_light")["levels"][0]["ranges"].__setitem__("obs_dropout", [0.1, 0.2]),
        "nudge default without 0": lambda p: f(p, "bump")["levels"][0].update(low=0.01, high=0.02),
        "delay default without 0": lambda p: f(p, "lag")["levels"][0].update(low=1, high=2),
        "variant not in the list given": lambda p: f(p, "other_objects")["levels"][1]["objects"].append("lightsaber"),
        "variant default is not the original": lambda p: f(p, "other_objects")["levels"][0].__setitem__("objects", ["pen"]),
        "original in a non-default level": lambda p: f(p, "other_objects")["levels"][2]["objects"].append(ORIGINAL),
        "direction without its size": lambda p: p["factors"].append({"name": "dir", "family": "sees_badly", "real_world_cause": "x", "how_it_shows": "y", "sets": "obs_bias_deg",
                                                                      "levels": [{"label": "a", "low": 0, "high": 10}, {"label": "b", "low": 10, "high": 20}], "default_level": 0}),
        "nudge frame out of 3..12": lambda p: f(p, "bump").update(sets=["nudge_slide_m", "nudge_frame"], levels=[{"label": "a", "ranges": {"nudge_slide_m": [0, 0], "nudge_frame": [3, 5]}},
                                                                                                                  {"label": "b", "ranges": {"nudge_slide_m": [0.03, 0.06], "nudge_frame": [1, 13]}}]),
        "setting in the wrong family": lambda p: f(p, "lag").__setitem__("family", "sees_badly"),
        "family neither covered nor not applicable": lambda p: p.__setitem__("factors", [x for x in p["factors"] if x["family"] != "changes_mid_task"]),
        "not applicable without a reason": lambda p: (p.__setitem__("factors", [x for x in p["factors"] if x["family"] != "changes_mid_task"]),
                                                      p.__setitem__("not_applicable", [{"family": "changes_mid_task", "why": ""}])),
        "same setting twice": lambda p: p["factors"].append(dict(copy.deepcopy(f(p, "lag")), name="lag2")),
        "missing real_world_cause": lambda p: f(p, "lag").pop("real_world_cause"),
        "measure in a simulator family": lambda p: f(p, "obj_pos").__setitem__("family", "robot_off"),
    }
    for name, edit in cases.items():
        plan = small_plan()
        edit(plan)
        errors, _, _ = validate(plan)
        check(f"validator rejects: {name}", bool(errors), "accepted")
    plan = small_plan()
    plan["factors"] = [x for x in plan["factors"] if x["family"] != "changes_mid_task"]
    plan["not_applicable"] = [{"family": "changes_mid_task", "why": "nothing moves the object in this test"}]
    check("validator accepts a family listed as not applicable with a reason", not validate(plan)[0], str(validate(plan)[0]))
    plan = small_plan()
    next(x for x in plan["factors"] if x["name"] == "above_rim")["levels"][0].update(low=0.02, high=0.05)
    errors, _, _ = validate(plan, context=True)
    check("variant check rejects a size measure whose default level a variant cannot meet", any("above_rim" in e and "cannot be met" in e for e in errors), str(errors))
    plan = small_plan()
    next(x for x in plan["factors"] if x["name"] == "slick_table")["levels"][0].update(low=0.9, high=1.1)
    check("scale default that contains 1.0 is accepted", not validate(plan)[0])


def builder(plan=None, **kw):
    task = dict(CTX["task"], key="unit")
    return B4.Builder4(plan or small_plan(), task, CTX["base"], CTX["sizes"], CTX["library"], CTX["offered"], **kw)


def levels_with(b, **chosen):
    levels = {f["name"]: f["default_level"] for f in b.factors}
    levels.update(chosen)
    return levels


def test_sim_draws():
    b = builder()
    case = dict(id="t1", mode="sweep", varied="bump", levels=levels_with(b, bump=1))
    r1, r2 = b.build(case), b.build(case)
    check("same case gives the same sim draw and seed", r1["sim"] == r2["sim"] and r1.get("spec") == r2.get("spec"), f"{r1['sim']} {r2['sim']}")
    s = r1["sim"]
    check("nudge: size in level, direction and frame drawn and recorded",
          0.03 <= s.get("nudge_slide_m", -1) <= 0.06 and -180 <= s.get("nudge_deg", 999) <= 180 and isinstance(s.get("nudge_frame"), int) and 3 <= s["nudge_frame"] <= 12, str(s))
    check("seed is the case's derived integer", s["seed"] == B4.case_seed("unit", "t1") and isinstance(s["seed"], int))
    other = b.build(dict(case, id="t2"))
    check("another case gets another seed and draw", other["sim"]["seed"] != s["seed"] and other["sim"]["nudge_deg"] != s["nudge_deg"])
    frames = {b.build(dict(case, id=f"f{k}"))["sim"]["nudge_frame"] for k in range(60)}
    check("nudge frames cover 3..12 and nothing else", frames == set(range(3, 13)), str(sorted(frames)))
    r = b.build(dict(id="t3", mode="sweep", varied="bumped_camera", levels=levels_with(b, bumped_camera=1)))
    check("bias: size and direction recorded together", set(r["sim"]) == {"obs_bias_m", "obs_bias_deg", "seed"} and 0.01 <= r["sim"]["obs_bias_m"] <= 0.02, str(r["sim"]))
    r = b.build(dict(id="t4", mode="default", varied=None, levels=levels_with(b)))
    check("default case carries only the seed", set(r["sim"]) == {"seed"}, str(r["sim"]))
    r = b.build(dict(id="t5", mode="sweep", varied="lag", levels=levels_with(b, lag=1)))
    check("delay frames are whole numbers in the level", isinstance(r["sim"]["action_delay_frames"], int) and 2 <= r["sim"]["action_delay_frames"] <= 4, str(r["sim"]))
    plan = small_plan()
    next(x for x in plan["factors"] if x["name"] == "bump")["levels"][1].update(low=0.0, high=0.0)
    r = builder(plan).build(dict(id="t6", mode="sweep", varied="bump", levels=levels_with(b, bump=1)))
    check("a zero-size nudge records no direction or frame", set(r["sim"]) == {"seed"}, str(r["sim"]))
    rs = [b.build(dict(id=f"g{k}", mode="sweep", varied="slick_table", levels=levels_with(b, slick_table=1))) for k in range(20)]
    check("scale draws lie in the level", all(0.05 <= r["sim"]["friction_table_scale"] <= 0.2 for r in rs))


def test_variants():
    b = builder()
    lib = CTX["library"]["objects"]
    built = []
    for k in range(40):
        r = b.build(dict(id=f"v{k}", mode="sweep", varied="other_objects", levels=levels_with(b, other_objects=k % 2 + 1)))
        if r["status"] == "built":
            built.append(r)
    check("most similar / thin variant cases build", len(built) >= 30, f"{len(built)}/40")
    ok, names = True, set()
    for r in built:
        names.add(r["object"])
        spec = json.loads(r["spec"])
        want = sorted(v * r["drawn"].get("object_size_scale", 1.0) for v in lib[r["object"]]["median_sorted_m"])
        ok &= all(abs(a - c) < 6e-5 for a, c in zip(sorted(spec["object"]["size_m"]), want))
        ok &= spec["target"]["kind"] == CTX["base"]["target"]["kind"] and spec["target"]["half_m"] == CTX["base"]["target"]["half_m"]
    check("variant sizes are the library median (times the size multiplier), target kept", ok)
    check("several variant names are used", len(names) >= 3, str(names))
    withref = [r for r in built if B4.has_reference(CTX["sizes"], r["object"])]
    nopen = [r for r in built if not B4.has_reference(CTX["sizes"], r["object"])]
    check("a variant with a reviewed reference passes the team's full checker", bool(withref) and all(
        r["checker"]["mode"].startswith("stage1+stage2 with") and check_output(r["spec"], B4.Contract("x", "mug", "in", r["object"], "mug"), CTX["sizes"])["passed"] for r in withref),
          str({r["object"] for r in withref}))
    check("a variant without a reference uses the reference-free checks", bool(nopen) and all("without object reference" in r["checker"]["mode"] for r in nopen),
          str({r["object"]: r["checker"]["mode"] for r in nopen}))
    r = b.build(dict(id="big", mode="sweep", varied="other_objects", levels=levels_with(b, other_objects=3)))
    check("an unfittable variant (bottle in a mug) is infeasible with that reason", r["status"] == "infeasible" and r["blocker"] == "object_variant:no_stance_fits_target", str(r.get("blocker")))
    flat = [r for r in built if r["object"] == "key"]
    check("the key is laid in a stance that fits the mug", all(r["checker"]["checks"]["object_fits_target"] for r in flat) and bool(flat))


def in_level(f, level, r):
    """Whether a built record meets a factor's level (measure value, drawn setting, sim setting, variant name)."""
    q = P.quantities(json.loads(r["spec"]))
    if f.get("measure"):
        return level["low"] <= P.compile_expr(f["measure"])[0](q) <= level["high"]
    if f["sets"] == P.VARIANT:
        return r["object"] in level["objects"]
    if f["sets"] == "object_stance":
        return r["drawn"]["object_stance"] in level["values"]
    for s, (lo, hi) in P.level_ranges(f, level).items():
        if s in P.SIM:
            v = r["sim"].get(s, P.NORMAL.get(P.SIM[s]["role"]))
        else:
            v = r["drawn"][s]
        if not lo - 1e-9 <= v <= hi + 1e-9:
            return False
    return True


def test_combined_and_sweeps():
    b = builder()
    cases = B4.big_cases(b.factors, default_pool=10, per_level=3, n_combined=40)
    records = [b.build_any(c) for c in cases]
    again = [b.build_any(c) for c in cases[-8:]]
    check("rerun gives identical records", [json.dumps(r, sort_keys=True) for r in records[-8:]] == [json.dumps(r, sort_keys=True) for r in again])
    combined = [r for r in records if r["mode"] == "combined"]
    cb = [r for r in combined if r["status"] == "built"]
    check("most combined cases build", len(cb) >= 0.8 * len(combined), f"{len(cb)}/{len(combined)}")
    fdict = {f["name"]: f for f in b.factors}
    check("combined cases meet every requested (final) level", all(in_level(f, f["levels"][r["levels"][n]], r) for r in cb for n, f in fdict.items()))
    check("combined cases record dealt levels and redraws", all("dealt_levels" in r and "level_redraws" in r for r in combined))
    sweeps = [r for r in records if r["mode"] == "sweep" and r["status"] == "built"]
    only = True
    for r in sweeps:
        f = fdict[r["varied"]]
        only &= all(r["levels"][n] == g["default_level"] for n, g in fdict.items() if n != r["varied"])
        allowed = {"seed"}
        if f.get("sets"):
            for s in P._set_names(f):
                allowed |= {s, *P.SIM.get(s, {}).get("pair", ())}
        only &= set(r["sim"]) <= allowed
        only &= (r["object"] == ORIGINAL) or f.get("sets") == P.VARIANT
    check("sweep cases differ from the default only in the swept factor and its settings", only and bool(sweeps))
    check("sweep and default cases meet every level", all(in_level(f, f["levels"][r["levels"][n]], r) for r in records if r["status"] == "built" and r["mode"] != "combined" for n, f in fdict.items()))
    defaults = [r for r in records if r["mode"] == "default"]
    check("default pool: all built, original object, only the seed in sim", all(r["status"] == "built" and r["object"] == ORIGINAL and set(r["sim"]) == {"seed"} for r in defaults))
    check("every built scene passes stage 1 and 2 through the team's checker or the reference-free rule",
          all(r["checker"]["stage1"] for r in records if r["status"] == "built"))
    # a combined case whose dealt levels contradict is repaired by redrawing
    plan = small_plan()
    plan["factors"].append({"name": "tall", "family": "task_specific", "real_world_cause": "tall object", "how_it_shows": "H",
                            "measure": "H", "levels": [{"label": "any", "low": 0.0, "high": 0.3}, {"label": "tall", "low": 0.12, "high": 0.3}], "default_level": 0})
    b2 = builder(plan)
    levels = levels_with(b2, other_objects=2, tall=1)          # thin/flat objects are never 12 cm tall
    r = b2.build(dict(id="x", mode="sweep", varied=None, levels=levels))
    check("contradicting levels fail as a plain case", r["status"] == "infeasible", r["status"])
    r = b2.build_combined(dict(id="x", mode="combined", varied=None, levels=levels))
    check("the combined sampler redraws them into a buildable case", r["status"] == "built" and r["level_redraws"] >= 1 and in_level(b2.by_name["tall"], b2.by_name["tall"]["levels"][r["levels"]["tall"]], r),
          f"{r['status']} {r.get('redraw_history')}")


if __name__ == "__main__":
    test_validator()
    test_sim_draws()
    test_variants()
    test_combined_and_sweeps()
    print(f"\n{len(FAILED)} failed" + (f": {FAILED}" if FAILED else ""))
    sys.exit(1 if FAILED else 0)
