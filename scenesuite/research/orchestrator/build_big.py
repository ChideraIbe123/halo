"""A larger one-factor-at-a-time suite from the same plans: 30 cases per level, only for the factors the simulator
runner applies today (geometry, sizes, rotation, stance), plus a large pool of all-default scenes as the baseline.

    cd sim-probes && python3 orchestrator/build_big.py marker_in_mug spoon_on_plate

Writes results/suite_v3big_<task>.jsonl and results/scenes_v3big_<task>.jsonl. Uses the builder of build_suite.py unchanged.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_suite as B  # noqa: E402
import plan_v3 as P  # noqa: E402
from factor_table import NOT_APPLIED  # noqa: E402

PER_LEVEL, DEFAULT_POOL = 30, 150


def cases_for(factors):
    defaults = {f["name"]: f["default_level"] for f in factors}
    cases = [dict(id=f"d{k:04d}", mode="default", varied=None, levels=dict(defaults)) for k in range(DEFAULT_POOL)]
    count = 0
    for factor in factors:
        if factor.get("sets") in NOT_APPLIED:
            continue
        for index in range(len(factor["levels"])):
            if index == factor["default_level"]:
                continue          # the default pool covers every factor's default level
            for _ in range(PER_LEVEL):
                levels = dict(defaults)
                levels[factor["name"]] = index
                cases.append(dict(id=f"b{count:05d}", mode="sweep", varied=factor["name"], levels=levels))
                count += 1
    return cases


def run(key):
    saved = json.loads((HERE / "results" / f"plan_v3_{key}.json").read_text())
    plan = saved["plan"]
    task, base, _ = P.load_task(saved["task"]["id"])
    task["key"] = key
    builder = B.Builder(plan, task, base, P.load_sizes())
    records = [builder.build(case) for case in cases_for(plan["factors"])]
    built = [r for r in records if r["status"] == "built"]
    with open(HERE / "results" / f"suite_v3big_{key}.jsonl", "w") as out:
        for r in records:
            out.write(json.dumps(r) + "\n")
    with open(HERE / "results" / f"scenes_v3big_{key}.jsonl", "w") as out:
        for r in built:
            out.write(json.dumps(dict(id=f"{key}-{r['case_id']}", spec=r["spec"], relation=task["contract"]["relation"])) + "\n")
    print(f"{key}: cases {len(records)} | built {len(built)} | default pool built {sum(r['mode'] == 'default' for r in built)} of {DEFAULT_POOL}")


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run(key)
