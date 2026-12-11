"""How far apart are two training seeds of the same recipe in one cell of the v5 condition table?

Two pairs of policies that differ only in training seed ran both suites: the team's better policies (better_s0,
better_s1) and the blind test's normal policies (blind_control_s0, blind_control_s1). For every cell (one non-default
level of one factor, 30 to 40 scenes) this reports the gap between the two seeds, and whether it is more than the luck
of which scenes each happened to solve (exact paired test on the scenes where exactly one of the two succeeds).

    python3 orchestrator/seed_gap_v5.py          # reads results/sim_v5_<task>.json and sim_v5_<task>_blind.json; writes results/seed_gap_v5.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent / "results"
TASKS = ("marker_in_mug", "spoon_on_plate")
SOURCES = (("", ("better_s0", "better_s1"), "team's better policies"), ("_blind", ("blind_control_s0", "blind_control_s1"), "blind test's normal policies"))
ALPHA = 0.01


def cells():
    out = []
    for task in TASKS:
        plan = json.loads((HERE / f"plan_v5_{task}.json").read_text())["plan"]
        suite = [json.loads(line) for line in (HERE / f"suite_v5_{task}.jsonl").read_text().splitlines() if line.strip()]
        for suffix, (a, b), label in SOURCES:
            sim = {r["id"]: r for r in json.loads((HERE / f"sim_v5_{task}{suffix}.json").read_text())}
            for f in plan["factors"]:
                for i, level in enumerate(f["levels"]):
                    rows = [sim[f"{task}-{c['case_id']}"] for c in suite if c["mode"] == "sweep" and c["varied"] == f["name"] and c["levels"][f["name"]] == i and c["status"] == "built"]
                    rows = [r for r in rows if r.get("stage3")]
                    if i == f["default_level"] or not 20 <= len(rows) <= 45:
                        continue
                    wa, wb = np.array([bool(r["policy"][a]) for r in rows]), np.array([bool(r["policy"][b]) for r in rows])
                    only_a, only_b = int((wa & ~wb).sum()), int((wb & ~wa).sum())
                    out.append(dict(task=task, recipe=label, factor=f["name"], level=level["label"], scenes=len(rows), seed0_percent=round(100 * float(wa.mean()), 1), seed1_percent=round(100 * float(wb.mean()), 1),
                                    gap_points=round(100 * abs(float(wa.mean()) - float(wb.mean())), 1), only_seed0_solves=only_a, only_seed1_solves=only_b,
                                    beyond_scene_luck=bool(only_a + only_b and binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue < ALPHA)))
    return out


def summary(group):
    gaps = np.array([c["gap_points"] for c in group])
    return dict(cells=len(group), median=round(float(np.median(gaps)), 1), percentile_90=round(float(np.percentile(gaps, 90)), 1), percentile_95=round(float(np.percentile(gaps, 95)), 1),
                largest=round(float(gaps.max()), 1), beyond_scene_luck=sum(c["beyond_scene_luck"] for c in group))


if __name__ == "__main__":
    table = cells()
    middle = lambda c: 10 < (c["seed0_percent"] + c["seed1_percent"]) / 2 < 90  # noqa: E731
    result = dict(note="gap between two training seeds of one recipe, per cell of 30 to 40 scenes", every_cell=summary(table), cells_between_10_and_90_percent=summary([c for c in table if middle(c)]),
                  cells_at_90_percent_or_more=summary([c for c in table if (c["seed0_percent"] + c["seed1_percent"]) / 2 >= 90]), cells=table)
    (HERE / "seed_gap_v5.json").write_text(json.dumps(result, indent=1) + "\n")
    for key in ("every_cell", "cells_between_10_and_90_percent", "cells_at_90_percent_or_more"):
        print(f"{key}: {result[key]}")
    print("cells where the two seeds differ by more than scene luck:")
    for c in sorted((c for c in table if c["beyond_scene_luck"]), key=lambda c: -c["gap_points"]):
        print(f"   {c['task']:15} {c['recipe']:28} {c['factor']} / {c['level'][:28]:28} {c['seed0_percent']}% against {c['seed1_percent']}% (only one solves: {c['only_seed0_solves']} against {c['only_seed1_solves']})")
