"""Orchestrator, plan format 2: a frontier model writes a test plan for one robot task, and code samples scenes from it.

Changes from the first test (expand_test.py): the model must cover a standard factor checklist and add task-specific
factors; every factor has levels ordered from easy to hard and a default; the sampler makes one-factor-at-a-time
sweeps as well as combined cases. The factors are those a policy that reads numbers (poses and sizes) can feel.

    cd sim-probes && OPENAI_API_KEY=... python3 orchestrator/plan_v2.py

Writes orchestrator/results/plan_v2.json. The key is read from the environment and never printed.
"""
import collections
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.llm import ask  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE, LEDGER, CAP = HERE / "cache", HERE / "results" / "ledger.json", 3.5
TASKS = {"marker_in_mug": "put the marker in the mug", "spoon_on_plate": "place the spoon on the plate"}
CHECKLIST = ("object position", "object rotation", "object size within what is real for this object", "whether the object lies flat or stands on end", "target position",
             "target size and how tight the fit is", "distance and direction from the object to the target", "number of other objects on the table",
             "kind of other objects (unrelated, easily confused with the object, easily confused with the target)",
             "where the other objects stand (far away, beside the object, between object and target, beside the target)", "friction", "object mass",
             "noise on the numbers the policy reads", "where the gripper starts")
PLAN = """A robot arm (a Franka Panda with a parallel gripper that opens 7.5 cm) works at a table in a physics simulator. The task is:

"{task}"

The policy under test reads numbers, not images: the gripper's pose, the object's pose and size, and the target's position and size. We want a test suite that shows which scene conditions make such a policy fail. Code will build several hundred scenes from your plan, so do not write scenes: write the plan.

What a scene can express:
- Every object is a box with a real-life size (length, width, height in metres), a centre on the table (x from 0.3 to 0.7 in front of the robot, y from -0.3 to 0.3) and a turn about the vertical axis (-90 to 90 degrees).
- One target with a position: a container (inner half-width 0.03 to 0.15, wall height up to 0.3) or a flat surface, round or square.
- Up to three other named objects on the table that are not part of the task.
- Simulator settings that code applies: friction between object and table, friction between object and fingers, object mass, noise added to the numbers the policy reads, the gripper's start position.

Standard factors. Cover each one, or list it under "not_applicable" with the reason:
{checklist}

Then add the factors that are specific to this task and that the standard list misses.

For every factor give 3 to 5 levels ordered from the easiest for a policy to the hardest, and say which level a normal scene has.

Answer with one JSON object and nothing else, in this form:
{{"factors": [{{"name": "short_name", "family": "standard" or "task_specific", "why_it_matters": "one phrase", "applies_through": "scene" or "other_objects" or "simulator",
              "levels": [{{"label": "...", "low": 0.0, "high": 1.0, "unit": "..."}}, {{"label": "...", "values": ["...", "..."]}}],
              "default_level": 0}}],
 "not_applicable": [{{"factor": "...", "why": "..."}}],
 "rules": ["a constraint the sampling must respect, in plain words"]}}
A level is either a numeric range (low, high, unit) or a list of values; use whichever fits the factor."""


def read_plan(text):
    try:
        return json.loads(text[text.find("{"): text.rfind("}") + 1])
    except json.JSONDecodeError:
        return {}


def usable(factor):
    """A factor code can sample: a name, at least two levels, each a numeric range or a non-empty value list, and a valid default."""
    levels = factor.get("levels")
    if not factor.get("name") or not isinstance(levels, list) or len(levels) < 2:
        return False
    for level in levels:
        is_range = isinstance(level.get("low"), (int, float)) and isinstance(level.get("high"), (int, float)) and level["low"] <= level["high"]
        if not is_range and not (isinstance(level.get("values"), list) and level["values"]):
            return False
    return isinstance(factor.get("default_level"), int) and 0 <= factor["default_level"] < len(levels)


def draw(level, rng):
    if isinstance(level.get("values"), list) and level["values"]:
        return str(rng.choice(level["values"]))
    return f"{rng.uniform(level['low'], level['high']):.3g} {level.get('unit', '')}".strip()


def sweep_cases(factors, per_level, seed):
    """One factor at a time: every level of every factor `per_level` times, all other factors at their default level."""
    rng, cases = random.Random(seed), []
    for factor in factors:
        for index, level in enumerate(factor["levels"]):
            for _ in range(per_level):
                levels = {f["name"]: f["default_level"] for f in factors}
                levels[factor["name"]] = index
                cases.append(dict(mode="sweep", varied=factor["name"], levels=levels, values={f["name"]: draw(f["levels"][levels[f["name"]]], rng) for f in factors}))
    return cases


def combined_cases(factors, n, seed):
    """All factors at once. Each factor's levels are dealt evenly over the cases, so every level appears about equally often."""
    rng = random.Random(seed)
    decks = {}
    for factor in factors:
        deck = [k % len(factor["levels"]) for k in range(n)]
        rng.shuffle(deck)
        decks[factor["name"]] = deck
    return [dict(mode="combined", varied=None, levels={f["name"]: decks[f["name"]][k] for f in factors},
                 values={f["name"]: draw(f["levels"][decks[f["name"]][k]], rng) for f in factors}) for k in range(n)]


def summarize(plan):
    factors = plan.get("factors", [])
    good = [f for f in factors if usable(f)]
    family = collections.Counter(f.get("family") for f in factors)
    through = collections.Counter(f.get("applies_through") for f in factors)
    return dict(factors=len(factors), usable_by_code=len(good), standard=family.get("standard", 0), task_specific=family.get("task_specific", 0), applies_through=dict(through),
                levels_per_factor=round(sum(len(f["levels"]) for f in good) / max(len(good), 1), 2), not_applicable=len(plan.get("not_applicable", [])), rules=len(plan.get("rules", []))), good


def run_task(key, task):
    reply = ask([{"role": "user", "content": PLAN.format(task=task, checklist="\n".join(f"- {item}" for item in CHECKLIST))}], cache_dir=str(CACHE), ledger=str(LEDGER), cap_dollars=CAP)
    plan = read_plan(reply["text"])
    summary, good = summarize(plan)
    sweeps, combined = sweep_cases(good, per_level=8, seed=20261209), combined_cases(good, n=300, seed=20261210)
    return key, dict(task=task, seconds=reply["seconds"], dollars=reply["dollars"], usage=reply["usage"], summary=summary, plan=plan,
                     sweep_cases=len(sweeps), combined_cases=len(combined), example_sweep=sweeps[:1], example_combined=combined[:1],
                     distinct_combined=len({json.dumps(c["values"], sort_keys=True) for c in combined}))


def main():
    with ThreadPoolExecutor(len(TASKS)) as pool:
        results = dict(pool.map(lambda kv: run_task(*kv), TASKS.items()))
    (HERE / "results" / "plan_v2.json").write_text(json.dumps(results, indent=1) + "\n")
    for r in results.values():
        print(f"\n=== {r['task']} === {r['seconds']} s, ${r['dollars']:.2f}, reasoning tokens {r['usage'].get('reasoning_tokens')}")
        print("  ", r["summary"], "| sweep cases", r["sweep_cases"], "| combined cases", r["combined_cases"], "(distinct", str(r["distinct_combined"]) + ")")
        for f in r["plan"].get("factors", []):
            labels = " < ".join(str(level.get("label"))[:26] for level in f.get("levels", []))
            print(f"   [{str(f.get('family'))[:8]:8}|{str(f.get('applies_through'))[:13]:13}] {str(f.get('name'))[:30]:30} default {f.get('default_level')} | {labels[:150]}")
        for item in r["plan"].get("not_applicable", []):
            print("   not applicable:", str(item.get("factor"))[:40], "-", str(item.get("why"))[:120])
        for rule in r["plan"].get("rules", [])[:10]:
            print("   rule:", str(rule)[:190])
    print("\nledger:", json.loads(LEDGER.read_text()))


if __name__ == "__main__":
    main()
