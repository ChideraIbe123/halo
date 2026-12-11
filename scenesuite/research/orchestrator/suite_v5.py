"""Suite format 5: the standard conditions on one scale for every task, the planner's own factors beside them, a random
pool of other objects, and pairs of conditions.

From a task's saved v4 plan (no model is called):
- every factor that sets a standard simulator setting is replaced by STANDARD's fixed levels in physical units, so a
  cell means the same thing in every task and steps are fine where success breaks; the planner's description of the
  real-world cause is kept;
- the planner's scene factors, measures and object groups are kept as written;
- the object factor gets one more level holding every offered object the planner did not group (the names Gemma used
  for this kind of task), as a random pool for finding weak regions nobody named in advance;
- cases: a pool with nothing changed, PER_LEVEL scenes for every non-default level, POOL scenes of the random pool,
  and PAIRS scenes with two factors changed at once (in place of every factor at once).

    cd sim-probes && python3 orchestrator/suite_v5.py [--tasks marker_in_mug spoon_on_plate]

Writes results/plan_v5_<task>.json, suite_v5_<task>.jsonl and scenes_v5_<task>.jsonl.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_suite_v4 as B4  # noqa: E402
import plan_v4 as P  # noqa: E402

SEED = 20261211
DEFAULT_POOL, PER_LEVEL, POOL, PAIRS, PAIR_REDRAWS = 200, 40, 300, 400, 30
MAX_LEVELS = 8
REST = "objects the planner did not group"

cm = lambda v: f"{100 * v:g} cm"  # noqa: E731
times = lambda v: f"{v:g} times normal"  # noqa: E731
frames = lambda v: f"{v:g} frames ({v / P.FPS:.2f} s)"  # noqa: E731
# setting: (factor name, what the level's number means, the levels after the normal one, how to print a level)
STANDARD = {
    "obs_noise_m": ("reading_jitter", "random error on the object position the policy reads, fresh every frame", (0.0025, 0.005, 0.01, 0.02, 0.03), cm),
    "obs_bias_m": ("reading_offset", "constant offset on the object position the policy reads", (0.005, 0.01, 0.015, 0.02, 0.03, 0.045), cm),
    "obs_dropout": ("stale_readings", "share of frames whose reading is the previous one", (0.25, 0.5, 0.9), lambda v: f"{100 * v:g}% of frames"),
    "obs_delay_frames": ("late_readings", "age of the reading", (2, 5, 10), frames),
    "friction_table_scale": ("table_friction", "friction between object and table", (2.0, 0.25, 0.05), times),
    "friction_finger_scale": ("pad_friction", "friction between object and finger pads", (0.5, 0.2, 0.1, 0.03), times),
    "object_mass_scale": ("object_mass", "mass of the object", (0.5, 2.5, 6.0), times),
    "grip_force_scale": ("grip_force", "closing force of the gripper", (0.6, 0.3, 0.15, 0.075), times),
    "action_noise_m": ("command_jitter", "random error on the commanded fingertip position, fresh every frame", (0.0025, 0.005, 0.01, 0.02), cm),
    "action_delay_frames": ("command_delay", "frames between a command and its execution", (1, 2, 3, 5, 8), frames),
    "calibration_offset_m": ("calibration_error", "camera-to-robot error: object and target both read shifted", (0.005, 0.01, 0.015, 0.02, 0.03, 0.045), cm),
    "nudge_slide_m": ("knock", "the object is knocked before the pickup, hard enough to slide this far", (0.01, 0.03, 0.06, 0.12), cm),
}


def standard_plan(saved):
    """The v5 plan for a saved v4 plan: standard factors first, then the planner's own."""
    by_setting = {f["sets"]: f for f in saved["plan"]["factors"] if isinstance(f.get("sets"), str)}
    factors = []
    for setting, (name, meaning, values, show) in STANDARD.items():
        normal = P.NORMAL[P.SIM[setting]["role"]]
        was = by_setting.get(setting, {})
        factors.append(dict(name=name, family=P.SIM[setting]["family"], source="standard", sets=setting, meaning=meaning,
                            real_world_cause=was.get("real_world_cause", meaning), how_it_shows=was.get("how_it_shows", meaning), planner_name=was.get("name"),
                            levels=[dict(label="normal", low=normal, high=normal)] + [dict(label=show(v), low=v, high=v, value=v) for v in values], default_level=0))
    used = set()
    for f in saved["plan"]["factors"]:
        if isinstance(f.get("sets"), str) and f["sets"] in STANDARD:
            continue
        f = dict(json.loads(json.dumps(f)), source="planner")
        if f.get("sets") == P.VARIANT:
            used = {o for level in f["levels"] for o in level["objects"]}
            rest = sorted(set(saved["offered_objects"]) - used)
            f["levels"].append(dict(label=REST, objects=rest, random_pool=True))
        factors.append(f)
    return dict(factors=factors, not_applicable=saved["plan"].get("not_applicable", []))


def cases_for(factors, rng):
    defaults = {f["name"]: f["default_level"] for f in factors}
    cases = [dict(id=f"d{k:04d}", mode="default", varied=None, levels=dict(defaults)) for k in range(DEFAULT_POOL)]
    count = 0
    for f in factors:
        for index, level in enumerate(f["levels"]):
            if index == f["default_level"]:
                continue
            for _ in range(POOL if level.get("random_pool") else (PER_LEVEL if f["source"] == "standard" else B4.PER_LEVEL)):
                cases.append(dict(id=f"s{count:05d}", mode="sweep", varied=f["name"], levels=dict(defaults, **{f["name"]: index})))
                count += 1
    return cases, defaults


def pair_case(factors, defaults, k, rng):
    a, b = rng.sample(factors, 2)
    levels = dict(defaults)
    for f in (a, b):
        levels[f["name"]] = rng.choice([i for i in range(len(f["levels"])) if i != f["default_level"]])
    return dict(id=f"p{k:04d}", mode="pair", varied=f"{a['name']}+{b['name']}", pair=[a["name"], b["name"]], levels=levels)


def run_task(key):
    saved = json.loads((HERE / "results" / f"plan_v4_{key}.json").read_text())
    plan = standard_plan(saved)
    ctx = P.context_for(saved["task"]["id"])
    task = dict(ctx["task"], key=key)
    P.MAX_LEVELS = MAX_LEVELS          # the standard grids are finer than a planner's two to five levels
    builder = B4.Builder4(plan, task, ctx["base"], ctx["sizes"], ctx["library"], saved["offered_objects"], seed=SEED)
    rng = random.Random(f"{SEED}:{key}:cases")
    cases, defaults = cases_for(plan["factors"], rng)
    records = [builder.build(c) for c in cases]
    for k in range(PAIRS):
        for attempt in range(PAIR_REDRAWS):
            record = builder.build(pair_case(plan["factors"], defaults, k, rng))
            if record["status"] == "built":
                break
        cases.append(dict(id=record["case_id"]))
        records.append(dict(record, pair=record["varied"].split("+"), pair_redraws=attempt))
    built = [r for r in records if r["status"] == "built"]
    scenes = [dict(id=f"{key}-{r['case_id']}", spec=r["spec"], relation=task["contract"]["relation"], sim=r["sim"]) for r in built]
    (HERE / "results" / f"plan_v5_{key}.json").write_text(json.dumps(dict(key=key, task=saved["task"], base_scene=saved["base_scene"], from_plan=f"plan_v4_{key}.json",
                                                                              offered_objects=saved["offered_objects"], plan=plan), indent=1) + "\n")
    with open(HERE / "results" / f"suite_v5_{key}.jsonl", "w") as out:
        out.writelines(json.dumps(r) + "\n" for r in records)
    with open(HERE / "results" / f"scenes_v5_{key}.jsonl", "w") as out:
        out.writelines(json.dumps(s) + "\n" for s in scenes)
    thin = [(f["name"], lv["label"], n) for f in plan["factors"] for i, lv in enumerate(f["levels"]) if i != f["default_level"]
            for n in [sum(r["status"] == "built" and r["mode"] == "sweep" and r["varied"] == f["name"] and r["levels"][f["name"]] == i for r in records)]
            if n < (POOL if lv.get("random_pool") else B4.PER_LEVEL)]
    pool = collections.Counter(r["object"] for r in built if r["mode"] == "sweep" and r["labels"].get(r["varied"]) == REST)
    print(f"{key}: factors {len(plan['factors'])} ({sum(f['source'] == 'standard' for f in plan['factors'])} standard), cases {len(records)}, built {len(built)}; "
          f"by mode {dict(collections.Counter(r['mode'] for r in built))}; random pool {sum(pool.values())} scenes over {len(pool)} objects; "
          f"not built: {dict(collections.Counter(r.get('blocker') for r in records if r['status'] != 'built').most_common(5))}; cells short of scenes: {thin}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="*", default=list(P.TASKS))
    for task_key in ap.parse_args().tasks:
        run_task(task_key)
