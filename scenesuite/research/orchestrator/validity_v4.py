"""Checks of the v4 suites that need no new simulation: is the factor table stable, does it predict the scenes where
every factor varies at once, and does it predict the team's own neutral test (scenes the suite never saw).

    python3 orchestrator/validity_v4.py

Reads results/plan_v4_<task>.json, suite_v4_<task>.jsonl, sim_v4_<task>.json, sim_neutral2_better.json and the
team's neutral2_v0.jsonl; writes results/validity_v4.json.
"""
import collections
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent / "results"
NEUTRAL = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private/scenespec/policy/neutral2_v0.jsonl")
TASKS = ("marker_in_mug", "spoon_on_plate")
POLICIES = ("better_s0", "better_s1")
GEOMETRY = ("scene_unexpected", "object_differs", "task_specific")          # families that change only what is on the table


def load(task):
    plan = json.loads((HERE / f"plan_v4_{task}.json").read_text())["plan"]
    suite = [json.loads(line) for line in (HERE / f"suite_v4_{task}.jsonl").read_text().splitlines() if line.strip()]
    sim = {r["id"]: r for r in json.loads((HERE / f"sim_v4_{task}.json").read_text())}
    for c in suite:
        c["row"] = sim.get(f"{task}-{c['case_id']}")
    return plan, [c for c in suite if c["row"] and c["row"].get("stage3")]


def wins(cases, policies=POLICIES):
    return [bool(c["row"]["policy"].get(p)) for c in cases for p in policies]


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def cells_of(plan, suite):
    out = {}
    for f in plan["factors"]:
        for i in range(len(f["levels"])):
            if i != f["default_level"]:
                out[(f["name"], i)] = sorted((c for c in suite if c["mode"] == "sweep" and c["varied"] == f["name"] and c["levels"][f["name"]] == i), key=lambda c: c["case_id"])
    return out


def stability(all_cells):
    """Per cell: one policy against the other, and one half of the scenes against the other half."""
    p0 = np.array([mean(wins(cs, POLICIES[:1])) for cs in all_cells])
    p1 = np.array([mean(wins(cs, POLICIES[1:])) for cs in all_cells])
    a = np.array([mean(wins(cs[0::2])) for cs in all_cells])
    b = np.array([mean(wins(cs[1::2])) for cs in all_cells])
    full = np.array([mean(wins(cs)) for cs in all_cells])
    low = full < 0.95
    r_pol, r_half = float(np.corrcoef(p0, p1)[0, 1]), float(np.corrcoef(a, b)[0, 1])
    return dict(cells=len(all_cells), cells_below_95=int(low.sum()), cells_at_100=int((full == 1.0).sum()),
                policy_vs_policy=dict(r=round(r_pol, 3), mean_gap_points=round(100 * float(np.abs(p0 - p1).mean()), 1), max_gap_points=round(100 * float(np.abs(p0 - p1).max()), 1),
                                      mean_gap_points_low_cells=round(100 * float(np.abs(p0 - p1)[low].mean()), 1)),
                half_vs_half=dict(r=round(r_half, 3), full_length_reliability=round(2 * r_half / (1 + r_half), 3), mean_gap_points=round(100 * float(np.abs(a - b).mean()), 1),
                                  max_gap_points=round(100 * float(np.abs(a - b).max()), 1), mean_gap_points_low_cells=round(100 * float(np.abs(a - b)[low].mean()), 1),
                                  low_cells_low_in_both_halves=int(((a < 0.95) & (b < 0.95) & low).sum())))


def combined(plan, suite, cells):
    """Predict each all-factors-at-once scene from the one-factor table alone: the product of its levels' rates."""
    rate = {key: mean(wins(cs)) for key, cs in cells.items()}
    rate_s = {key: mean(bool(c["row"].get("scripted")) for c in cs) for key, cs in cells.items()}
    cases = [c for c in suite if c["mode"] == "combined"]
    predicted, weakest, predicted_s, off = [], [], [], []
    for c in cases:
        own = [rate.get((f["name"], c["levels"][f["name"]]), 1.0) for f in plan["factors"]]
        predicted.append(math.prod(own))
        weakest.append(min(own))
        predicted_s.append(math.prod(rate_s.get((f["name"], c["levels"][f["name"]]), 1.0) for f in plan["factors"]))
        off.append(sum(c["levels"][f["name"]] != f["default_level"] for f in plan["factors"]))
    actual = np.array([[bool(c["row"]["policy"].get(p)) for p in POLICIES] for c in cases], dtype=float)
    scene_rate = actual.mean(axis=1)
    y, score = actual.reshape(-1), np.repeat(predicted, len(POLICIES))
    bins = []
    for low, high in ((0.0, 0.02), (0.02, 0.2), (0.2, 0.6), (0.6, 1.01)):
        inside = [(p, s) for p, s in zip(predicted, scene_rate) if low <= p < high]
        bins.append(dict(predicted_from=low, predicted_to=min(high, 1.0), scenes=len(inside), predicted_percent=round(100 * mean(p for p, _ in inside), 1) if inside else None,
                         actual_percent=round(100 * mean(s for _, s in inside), 1) if inside else None))
    scripted = np.array([bool(c["row"].get("scripted")) for c in cases], dtype=float)
    return dict(scenes=len(cases), factors_off_default_mean=round(mean(off), 1), predicted_percent=round(100 * mean(predicted), 1), weakest_link_percent=round(100 * mean(weakest), 1),
                actual_percent=round(100 * float(y.mean()), 1), auc=round(float(roc_auc_score(y, score)), 3), bins=bins,
                scripted_predicted_percent=round(100 * mean(predicted_s), 1), scripted_actual_percent=round(100 * float(scripted.mean()), 1),
                scripted_auc=round(float(roc_auc_score(scripted, predicted_s)), 3) if 0 < scripted.mean() < 1 else None)


def geometry_rows(plans_suites):
    """Suite scenes where only the table contents change: features and outcomes for a size-to-success model."""
    x, y = [], []
    for task, (plan, suite) in plans_suites.items():
        family = {f["name"]: f["family"] for f in plan["factors"]}
        for c in suite:
            if c["mode"] == "default" or (c["mode"] == "sweep" and family[c["varied"]] in GEOMETRY):
                s = c["scene"]
                spec = json.loads(c["spec"])
                for p in POLICIES:
                    x.append(features(s["L"], s["W"], s["H"], spec["target"]["kind"] == "container"))
                    y.append(bool(c["row"]["policy"].get(p)))
    return np.array(x), np.array(y)


def features(length, width, height, container):
    return [math.log(width), math.log(height), math.log(length), float(container)]


def neutral(plans_suites):
    x, y = geometry_rows(plans_suites)
    scenes = {r["id"]: r for r in (json.loads(line) for line in NEUTRAL.read_text().splitlines() if line.strip())}
    rows = json.loads((HERE / "sim_neutral2_better.json").read_text())
    nx, ny, solved, meta = [], [], [], []
    for r in rows:
        scene = scenes[r["id"]]
        spec = json.loads(scene["spec"])
        length, width, height = spec["object"]["size_m"]
        for p in POLICIES:
            nx.append(features(length, width, height, spec["target"]["kind"] == "container"))
            ny.append(bool(r.get("policy", {}).get(p)))
            solved.append(bool(r.get("stage3")) and bool(r.get("scripted")))
            meta.append(dict(width=width, height=height, relation=scene["contract"]["relation"], yaw=scene["yaw_group"], target=scene["target_name"]))
    nx, ny, solved = np.array(nx), np.array(ny), np.array(solved)
    out = dict(suite_trials=int(len(y)), suite_success_percent=round(100 * float(y.mean()), 1), neutral_trials=int(len(ny)), neutral_success_percent=round(100 * float(ny.mean()), 1),
               neutral_solved_by_scripted_trials=int(solved.sum()), neutral_success_percent_solved=round(100 * float(ny[solved].mean()), 1), models={})
    for name, model in (("logistic", LogisticRegression(C=1.0, max_iter=2000)), ("tree_depth3", DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0))):
        model.fit(x, y)
        p = model.predict_proba(nx)[:, 1]
        said_fail = p < 0.5
        out["models"][name] = dict(
            auc_all=round(float(roc_auc_score(ny, p)), 3), auc_solved=round(float(roc_auc_score(ny[solved], p[solved])), 3),
            accuracy_solved=round(100 * float(((p >= 0.5) == ny)[solved].mean()), 1), majority_accuracy_solved=round(100 * max(float(ny[solved].mean()), 1 - float(ny[solved].mean())), 1),
            predicted_success_percent_solved=round(100 * float(p[solved].mean()), 1),
            said_fail_trials=int((said_fail & solved).sum()), actual_success_when_said_fail=round(100 * float(ny[said_fail & solved].mean()), 1) if (said_fail & solved).any() else None,
            said_pass_trials=int((~said_fail & solved).sum()), actual_success_when_said_pass=round(100 * float(ny[~said_fail & solved].mean()), 1),
            share_of_failures_said_fail=round(100 * float((said_fail & solved & ~ny).sum()) / max(1, int((solved & ~ny).sum())), 1))
        if name == "tree_depth3":
            left = [m for m, ok, s, f in zip(meta, ny, solved, said_fail) if s and not f]
            lost = [m for m, ok, s, f in zip(meta, ny, solved, said_fail) if s and not f and not ok]
            def share(key):
                total, bad = collections.Counter(m[key] for m in left), collections.Counter(m[key] for m in lost)
                return {k: f"{bad[k]}/{total[k]}" for k in sorted(total, key=lambda k: -total[k])}
            out["unexplained_failures"] = dict(trials=len(lost), of=len(left), by_relation=share("relation"), by_yaw=share("yaw"), by_target=share("target"),
                                               low_or_narrow=sum(m["height"] < 0.02 or m["width"] < 0.015 for m in lost))
    return out


def failure_steps(suite, factor):
    by = collections.defaultdict(collections.Counter)
    for c in suite:
        if c["mode"] == "sweep" and c["varied"] == factor:
            for p in POLICIES:
                by[c["labels"][factor]][",".join(c["row"]["failed"].get(p) or ["none"])] += 1
    return {label: dict(counts.most_common(4)) for label, counts in by.items()}


if __name__ == "__main__":
    data = {task: load(task) for task in TASKS}
    cells = {task: cells_of(*data[task]) for task in TASKS}
    result = dict(stability=stability([cs for task in TASKS for cs in cells[task].values()]),
                  combined={task: combined(*data[task], cells[task]) for task in TASKS}, neutral=neutral(data),
                  unsolvable_cells={task: {f"{k[0]}:{k[1]}": round(100 * mean(bool(c["row"].get("scripted")) for c in cs), 1) for k, cs in cells[task].items()
                                           if mean(bool(c["row"].get("scripted")) for c in cs) < 0.9} for task in TASKS},
                  failure_steps={"marker_in_mug pregrasp_bump": failure_steps(data["marker_in_mug"][1], "pregrasp_bump"),
                                 "marker_in_mug command_queue": failure_steps(data["marker_in_mug"][1], "command_queue"),
                                 "spoon_on_plate pad_traction": failure_steps(data["spoon_on_plate"][1], "pad_traction")})
    (HERE / "validity_v4.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
