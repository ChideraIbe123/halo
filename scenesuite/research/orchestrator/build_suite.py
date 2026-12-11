"""Realiser for plan format 3: draw cases from a validated plan and turn each into a concrete, checked scene.

For every case: the directly set parameters are drawn from their level ranges (multipliers clipped to the reviewed
real-size range of the name), Gemma's scene is restanced and resized, measures that need no positions are checked,
then object and target centres are drawn by rejection sampling over the table until every measure factor lies in its
level's range and the team's checker (stage 1 and stage 2 with the size references) passes. A case that finds no scene
within the draw budget is infeasible, labelled with the factor or check that blocked most often.

Seeded throughout: each case has its own generator seeded by (SEED, task, case id), so a rerun gives the same suite.
Stage 3 (compile and settle) is off; pass --menagerie to switch it on once the robot files are on this machine.

    cd sim-probes && python3 orchestrator/build_suite.py [--menagerie <path>]

Reads orchestrator/results/plan_v3_<task>.json; writes suite_v3_<task>.jsonl, scenes_v3_<task>.jsonl, summary_v3.json.
"""
import argparse
import collections
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan_v3 as P  # noqa: E402  (puts the team's package on sys.path)
from scenespec.checker import check_output  # noqa: E402
from scenespec.geometry import Contract, check_geometry  # noqa: E402
from scenespec.spec import SIZE_M, TARGET_HALF_M, TARGET_HEIGHT_M, parse_spec  # noqa: E402

SEED = 20261209
MAX_DRAWS = 5000            # position draws per case
PARAM_TRIES = 200           # parameter draws per case (sizes, yaw, stance) before the case is called infeasible
N_SWEEP, N_COMBINED = 500, 300
YAW_LIMIT_RAD = 1.570       # rounding to 3 decimals must stay inside the spec's +-pi/2
POSITION_NAMES = frozenset({"ox", "oy", "tx", "ty", "object_radius", "target_radius", "carry_distance", "carry_bearing_deg", "start_gap",
                            "object_base_distance", "target_base_distance", "object_bearing_deg", "target_bearing_deg", "yaw_to_carry_deg"})
SCALE_PARAMS = ("object_size_scale", "object_length_scale", "target_size_scale", "target_height_scale")
POSITION_CHECK = "not_in_goal_at_start"      # the only stage 2 check that depends on positions


# ---------------------------------------------------------------------------------------------- cases
def sweep_cases(factors, per_level):
    """One factor at a time: every level of every factor `per_level` times, every other factor at its default level."""
    cases = []
    for f in factors:
        for index in range(len(f["levels"])):
            for _ in range(per_level):
                levels = {g["name"]: g["default_level"] for g in factors}
                levels[f["name"]] = index
                cases.append(dict(id=f"s{len(cases):04d}", mode="sweep", varied=f["name"], levels=levels))
    return cases


def combined_cases(factors, n, seed):
    """All factors at once; each factor's levels dealt evenly over the cases and shuffled."""
    rng = random.Random(seed)
    decks = {}
    for f in factors:
        deck = [k % len(f["levels"]) for k in range(n)]
        rng.shuffle(deck)
        decks[f["name"]] = deck
    return [dict(id=f"c{k:04d}", mode="combined", varied=None, levels={f["name"]: decks[f["name"]][k] for f in factors}) for k in range(n)]


def make_cases(factors, n_sweep=N_SWEEP, n_combined=N_COMBINED, seed=SEED):
    per_level = max(1, round(n_sweep / sum(len(f["levels"]) for f in factors)))
    return sweep_cases(factors, per_level) + combined_cases(factors, n_combined, seed + 1)


# ---------------------------------------------------------------------------------------------- scene edits
def restance(size, stance):
    """Extents [L, W, H] for a stance. flat: longest along x, smallest vertical; on_end: longest vertical."""
    a, b, c = sorted(size)
    return {"as_written": list(size), "flat": [c, b, a], "on_end": [b, a, c]}[stance]


def _interval(level_lo, level_hi, room):
    lo, hi = max(level_lo, room[0] * (1 + 1e-3)), min(level_hi, room[1] * (1 - 1e-3))       # margin so rounding stays inside
    return (lo, hi) if lo <= hi else None


def draw_params(set_factors, case, room, rng):
    """(values {param: value}, blocker or None). A multiplier is drawn from its level range clipped to the size room."""
    values = {}
    for f in set_factors:
        param, level = P.PARAMS[f["sets"]], f["levels"][case["levels"][f["name"]]]
        if param["kind"] == "cat":
            values[f["sets"]] = rng.choice(level["values"])
            continue
        lo, hi = float(level["low"]), float(level["high"])
        if f["sets"] in SCALE_PARAMS:
            span = _interval(lo, hi, room[f["sets"]])
            if span is None:
                return values, f"{f['name']}:outside_reviewed_size_range"
            lo, hi = span
        if param.get("integer"):
            value = rng.randint(math.ceil(lo), math.floor(hi))
        else:
            value = rng.uniform(lo, hi)
            if level.get("both_signs") and rng.random() < 0.5:
                value = -value
        values[f["sets"]] = value
        if f["sets"] == "gripper_start_offset_m":
            values["gripper_start_bearing_deg"] = rng.uniform(-180.0, 180.0)
    return values, None


def apply_params(base, values):
    """A new spec dict: base with stance, multipliers and yaw applied and every number rounded as dump_spec rounds it.
    Positions are left as in base; the search overwrites them."""
    scene = json.loads(json.dumps(base))
    o, t = scene["object"], scene["target"]
    size = restance(o["size_m"], values.get("object_stance", "as_written"))
    size = [v * values.get("object_size_scale", 1.0) for v in size]
    longest = max(range(3), key=lambda i: size[i])
    size[longest] *= values.get("object_length_scale", 1.0)
    o["size_m"] = [round(min(SIZE_M[1], max(SIZE_M[0], v)), 4) for v in size]
    if "object_yaw_deg" in values:
        o["yaw_rad"] = round(max(-YAW_LIMIT_RAD, min(YAW_LIMIT_RAD, math.radians(values["object_yaw_deg"]))), 3)
    t["half_m"] = round(min(TARGET_HALF_M[1], max(TARGET_HALF_M[0], t["half_m"] * values.get("target_size_scale", 1.0))), 4)
    t["height_m"] = round(min(TARGET_HEIGHT_M[1], max(TARGET_HEIGHT_M[0], t["height_m"] * values.get("target_height_scale", 1.0))), 4)
    return scene


# ---------------------------------------------------------------------------------------------- one case
class Builder:
    """Realises cases of one plan on one base scene. `sim` is the checker's stage 3 callable or None."""

    def __init__(self, plan, task, base, sizes, sim=None, max_draws=MAX_DRAWS, param_tries=PARAM_TRIES, seed=SEED):
        errors, compiled = P.validate(plan)
        if errors:
            raise ValueError(f"plan not valid: {errors}")
        self.plan, self.task, self.base, self.sizes, self.sim = plan, task, base, sizes, sim
        self.max_draws, self.param_tries, self.seed = max_draws, param_tries, seed
        self.factors = plan["factors"]
        self.set_factors = [f for f in self.factors if f.get("sets")]
        self.measures = []                       # (factor, function, needs positions)
        for f in self.factors:
            if f.get("measure"):
                fn, used = P.compile_expr(f["measure"])
                self.measures.append((f, fn, bool(POSITION_NAMES & set(used))))
        c = task["contract"]
        self.contract = Contract(c["object"], c["target"], c["relation"], c["object_name"], c["target_name"])
        self.room = P.size_room(base, c, sizes)

    def _measure(self, fn, q):
        try:
            return fn(q)
        except (ArithmeticError, ValueError):
            return None

    def build(self, case):
        rng = random.Random(f"{self.seed}:{self.task['key']}:{case['id']}")
        blocks = collections.Counter()
        ranges = {f["name"]: f["levels"][case["levels"][f["name"]]] for f in self.factors}
        record = dict(case_id=case["id"], task=self.task["key"], mode=case["mode"], varied=case["varied"], levels=case["levels"],
                      labels={name: lv["label"] for name, lv in ranges.items()})
        geo_contract = self.contract
        # 1. parameters, with the position-free measures and checks tested before any position is drawn
        for tries in range(1, self.param_tries + 1):
            values, blocker = draw_params(self.set_factors, case, self.room, rng)
            if blocker:
                return dict(record, status="infeasible", blocker=blocker, blocks={blocker: 1}, param_tries=tries, draws=0)
            scene = apply_params(self.base, values)
            q = P.quantities(scene)
            bad = [f["name"] for f, fn, pos in self.measures if not pos and not _inside(self._measure(fn, q), ranges[f["name"]])]
            geo = check_geometry(parse_spec(json.dumps(scene)), geo_contract, self.sizes)
            bad += [f"check:{k}" for k, v in geo.items() if k != POSITION_CHECK and v is not True]
            if not bad:
                break
            blocks.update(bad)
        else:
            return dict(record, status="infeasible", blocker=blocks.most_common(1)[0][0], blocks=dict(blocks.most_common(6)), param_tries=self.param_tries, draws=0)
        # 2. positions by rejection sampling
        position_measures = [(f, fn) for f, fn, pos in self.measures if pos]
        for draw in range(1, self.max_draws + 1):
            scene["object"]["xy_m"] = [round(rng.uniform(*P.X_M), 3), round(rng.uniform(*P.Y_M), 3)]
            scene["target"]["xy_m"] = [round(rng.uniform(*P.X_M), 3), round(rng.uniform(*P.Y_M), 3)]
            q = P.quantities(scene)
            bad = [f["name"] for f, fn in position_measures if not _inside(self._measure(fn, q), ranges[f["name"]])]
            if bad:
                blocks.update(bad)
                continue
            text = json.dumps(scene)
            report = check_output(text, self.contract, self.sizes, sim=self.sim)
            if not report["passed"]:
                blocks.update(f"check:{k}" for k, v in report["checks"].items() if v is not True)
                continue
            measured = {f["name"]: round(fn(q), 6) for f, fn, _ in self.measures}
            return dict(record, status="built", draws=draw, param_tries=tries, drawn={k: (round(v, 6) if isinstance(v, float) else v) for k, v in values.items()},
                        measured=measured, scene=dict(ox=q["ox"], oy=q["oy"], tx=q["tx"], ty=q["ty"], L=q["L"], W=q["W"], H=q["H"], yaw_deg=round(q["yaw_deg"], 3),
                                                      target_half=q["target_half"], target_height=q["target_height"]),
                        checker=dict(stage1=report["stage1"], stage2=report["stage2"], stage3=report["stage3"], passed=report["passed"], checks=report["checks"]),
                        spec=text, blocks=dict(blocks.most_common(6)))
        return dict(record, status="infeasible", blocker=blocks.most_common(1)[0][0] if blocks else "none", blocks=dict(blocks.most_common(6)),
                    param_tries=tries, draws=self.max_draws)


def _inside(value, level):
    return value is not None and level["low"] <= value <= level["high"]


# ---------------------------------------------------------------------------------------------- suite and summary
def yield_table(records, factors):
    sweeps = collections.defaultdict(lambda: [0, 0])
    for r in records:
        if r["mode"] == "sweep":
            sweeps[(r["varied"], r["levels"][r["varied"]])][0 if r["status"] == "built" else 1] += 1
    table = []
    for f in factors:
        for k, lv in enumerate(f["levels"]):
            b, i = sweeps.get((f["name"], k), [0, 0])
            table.append(dict(factor=f["name"], level=k, label=lv["label"], default=k == f["default_level"], built=b, infeasible=i))
    combined = [r for r in records if r["mode"] == "combined"]
    return table, dict(built=sum(r["status"] == "built" for r in combined), infeasible=sum(r["status"] != "built" for r in combined))


def spread(values):
    return dict(min=round(min(values), 4), max=round(max(values), 4), sd=round(statistics.pstdev(values), 4), distinct=len(set(values))) if values else None


def gemma_spread():
    """Spread of positions and yaw in the donor-vote answers across every development task (for comparison)."""
    answers = json.loads(P.ANSWERS_PATH.read_text())["donor_vote"]["results"]
    pts = []
    for r in answers:
        try:
            pts.append(json.loads(r["output"]))
        except (json.JSONDecodeError, TypeError):
            pass
    pts = [p for p in pts if isinstance(p, dict) and "object" in p and "target" in p]
    get = lambda fn: [fn(p) for p in pts]  # noqa: E731
    return dict(answers=len(pts), ox=spread(get(lambda p: p["object"]["xy_m"][0])), oy=spread(get(lambda p: p["object"]["xy_m"][1])),
                tx=spread(get(lambda p: p["target"]["xy_m"][0])), ty=spread(get(lambda p: p["target"]["xy_m"][1])),
                yaw_deg=spread(get(lambda p: round(math.degrees(p["object"]["yaw_rad"]), 3))))


def run_task(key, sim=None):
    saved = json.loads((HERE / "results" / f"plan_v3_{key}.json").read_text())
    plan = saved["plan"]
    errors, _ = P.validate(plan)
    if errors:
        raise SystemExit(f"{key}: plan not valid: {errors}")
    task, base, base_text = P.load_task(saved["task"]["id"])
    task["key"] = key
    sizes = P.load_sizes()
    builder = Builder(plan, task, base, sizes, sim=sim)
    base_report = check_output(base_text, builder.contract, sizes)
    cases = make_cases(plan["factors"])
    began = time.time()
    records = [builder.build(c) for c in cases]
    seconds = round(time.time() - began, 1)
    with open(HERE / "results" / f"suite_v3_{key}.jsonl", "w") as out:
        for r in records:
            out.write(json.dumps(r) + "\n")
    built = [r for r in records if r["status"] == "built"]
    with open(HERE / "results" / f"scenes_v3_{key}.jsonl", "w") as out:
        for r in built:
            out.write(json.dumps(dict(id=f"{key}-{r['case_id']}", spec=r["spec"], relation=task["contract"]["relation"])) + "\n")
    table, combined = yield_table(records, plan["factors"])
    base_q = P.quantities(base)
    base_levels = {}
    for f, fn, _ in builder.measures:
        value = builder._measure(fn, base_q)
        base_levels[f["name"]] = dict(value=None if value is None else round(value, 4), level=next((k for k, lv in enumerate(f["levels"]) if _inside(value, lv)), None))
    get = lambda name: [r["scene"][name] for r in built]  # noqa: E731
    return dict(
        task=task, base_scene=base, base_passes_checker=base_report["passed"], base_checks=base_report["checks"], base_measures=base_levels,
        factors=len(plan["factors"]), sets=sum(bool(f.get("sets")) for f in plan["factors"]), measures=sum(bool(f.get("measure")) for f in plan["factors"]),
        cases=len(records), sweep_cases=sum(r["mode"] == "sweep" for r in records), combined_cases=len(records) - sum(r["mode"] == "sweep" for r in records),
        built=len(built), sweep_built=sum(r["mode"] == "sweep" for r in built), combined=combined, yield_by_factor_level=table,
        infeasible_blockers=dict(collections.Counter(r["blocker"] for r in records if r["status"] != "built").most_common()),
        infeasible_blockers_by_mode={m: dict(collections.Counter(r["blocker"] for r in records if r["status"] != "built" and r["mode"] == m).most_common()) for m in ("sweep", "combined")},
        infeasible_at_parameter_stage=sum(r["status"] != "built" and r["draws"] == 0 for r in records),
        draws_built=dict(mean=round(statistics.mean(r["draws"] for r in built), 1), max=max(r["draws"] for r in built)) if built else None,
        variety=dict(suite={n: spread(get(n)) for n in ("ox", "oy", "tx", "ty", "yaw_deg", "L", "W", "H", "target_half", "target_height")},
                     base={n: base_q[n] for n in ("ox", "oy", "tx", "ty", "yaw_deg", "L", "W", "H", "target_half", "target_height")}),
        build_seconds=seconds, stage3=sim is not None, seed=SEED, max_draws=MAX_DRAWS, param_tries=PARAM_TRIES,
        plan_seconds=saved["seconds"], plan_dollars=saved["dollars"], plan_attempts=len(saved["attempts"]), plan_first_errors=saved["attempts"][0]["errors"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--menagerie", default=None, help="robot files folder: switches on checker stage 3 (needs mujoco)")
    ap.add_argument("--tasks", nargs="*", default=list(P.TASKS))
    args = ap.parse_args()
    sim = None
    if args.menagerie:
        from scenespec.simcheck import check_sim  # noqa: PLC0415 - needs mujoco and the robot files

        sim = lambda spec, relation: check_sim(spec, relation, Path(args.menagerie))  # noqa: E731
    summary = {key: run_task(key, sim) for key in args.tasks}
    summary["gemma_dev_spread"] = gemma_spread()
    (HERE / "results" / "summary_v3.json").write_text(json.dumps(summary, indent=1) + "\n")
    for key in args.tasks:
        s = summary[key]
        print(f"\n=== {s['task']['text']} === factors {s['factors']} (sets {s['sets']}, measures {s['measures']}); built {s['built']}/{s['cases']} "
              f"(sweep {s['sweep_built']}/{s['sweep_cases']}, combined {s['combined']['built']}/{s['combined_cases']}); {s['build_seconds']} s; base passes {s['base_passes_checker']}")
        for row in s["yield_by_factor_level"]:
            print(f"   {row['factor'][:28]:28} {row['level']} {row['label'][:24]:24} {'*' if row['default'] else ' '} built {row['built']:3} infeasible {row['infeasible']:3}")
        print("   blockers:", s["infeasible_blockers"])


if __name__ == "__main__":
    main()
