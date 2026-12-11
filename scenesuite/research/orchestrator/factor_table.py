"""Join a built suite with its simulator rows: for every factor and level, how many scenes settle, how many the
scripted controller solves, and how often each policy succeeds on the scenes the scripted controller solved.

    python3 orchestrator/factor_table.py marker_in_mug spoon_on_plate

Reads results/plan_v3_<task>.json, suite_v3_<task>.jsonl and sim_<task>.json; writes results/factor_table_<task>.json.
Factors whose setting the simulator runner does not apply yet are listed apart and left out of the table.
"""
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"
NOT_APPLIED = {"friction_table", "friction_finger", "object_mass_scale", "state_noise_m", "gripper_start_offset_m", "gripper_start_bearing_deg",
               "distractor_count", "distractor_kind", "distractor_placement"}


def table(task):
    plan = json.loads((HERE / f"plan_v3_{task}.json").read_text())["plan"]
    suite = [json.loads(line) for line in (HERE / f"suite_v3_{task}.jsonl").read_text().splitlines() if line.strip()]
    sim = {row["id"]: row for row in json.loads((HERE / f"sim_{task}.json").read_text())}
    policies = sorted({name for row in sim.values() for name in row.get("policy", {})})
    factors = {f["name"]: f for f in plan["factors"]}
    applied = [name for name, f in factors.items() if f.get("sets") not in NOT_APPLIED]
    skipped = [name for name in factors if name not in applied]

    def count(cases):
        rows = [sim.get(f"{task}-{c['case_id']}") for c in cases if c["status"] == "built"]
        rows = [r for r in rows if r is not None]
        solved = [r for r in rows if r.get("stage3") and r.get("scripted")]
        out = dict(cases=len(cases), built=sum(c["status"] == "built" for c in cases), simulated=len(rows), settles=sum(bool(r.get("stage3")) for r in rows), scripted_solves=len(solved))
        for name in policies:
            out[name] = sum(bool(r["policy"].get(name)) for r in solved)
        return out

    result = dict(task=task, policies=policies, factors_not_applied_yet=skipped, by_factor={})
    sweeps = [c for c in suite if c["mode"] == "sweep"]
    result["all_sweep_cases"] = count(sweeps)
    result["combined_cases"] = count([c for c in suite if c["mode"] == "combined"])
    for name in applied:
        levels = factors[name]["levels"]
        own = [c for c in sweeps if c["varied"] == name]
        result["by_factor"][name] = dict(family=factors[name].get("family"), default_level=factors[name]["default_level"],
                                         levels=[dict(label=level["label"], **count([c for c in own if c["levels"][name] == index])) for index, level in enumerate(levels)])
    # scenes with every factor at its default: each sweep's default-level cases
    defaults = [c for c in sweeps if c["levels"][c["varied"]] == factors[c["varied"]]["default_level"]]
    result["default_scenes"] = count(defaults)
    (HERE / f"factor_table_{task}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def show(result):
    pol = result["policies"]
    print(f"\n=== {result['task']} ===")
    for label in ("all_sweep_cases", "default_scenes", "combined_cases"):
        r = result[label]
        print(f"{label:18} built {r['built']:4} | settles {r['settles']:4} | scripted solves {r['scripted_solves']:4} | " + " ".join(f"{p} {r[p]}" for p in pol))
    print("not applied by the runner yet:", ", ".join(result["factors_not_applied_yet"]))
    print(f"{'factor / level':52} {'built':>5} {'settle':>6} {'solved':>6}  " + " ".join(f"{p[:12]:>12}" for p in pol))
    for name, f in result["by_factor"].items():
        print(f"{name} [{f['family']}]")
        for index, level in enumerate(f["levels"]):
            mark = "*" if index == f["default_level"] else " "
            print(f"  {mark}{level['label'][:49]:49} {level['built']:5} {level['settles']:6} {level['scripted_solves']:6}  " + " ".join(f"{level[p]:12}" for p in pol))


if __name__ == "__main__":
    for task in sys.argv[1:]:
        show(table(task))
