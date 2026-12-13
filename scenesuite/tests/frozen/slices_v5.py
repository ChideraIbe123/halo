"""Find weak regions nobody named in advance: over the scenes with no disturbance (nothing changed, the planner's
scene factors, every other object), where in the space of things the policy reads does it fail although the scripted
controller succeeds?

Two views of the same scenes: for each scene quantity the one threshold that best separates failures (with the rate
on each side), and the leaves of a small decision tree over all quantities. A region is reported only when its
failure rate differs from the rest by more than chance (chi-square, corrected for the number of quantities tried).

    python3 orchestrator/slices_v5.py [--suffix _name] [--policies a,b] [marker_in_mug spoon_on_plate]

Reads results/plan_v5_<task>.json, suite_v5_<task>.jsonl and sim_v5_<task><suffix>.json; writes
results/slices_v5_<task><suffix>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency
from sklearn.tree import DecisionTreeClassifier, _tree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_quantities import FEATURES  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
QUIET = ("scene_unexpected", "object_differs", "task_specific")          # factor families that only change what is on the table
MIN_SIDE = 25
def load(task, suffix, only, pool_only=False):
    plan = json.loads((HERE / f"plan_v5_{task}.json").read_text())["plan"]
    family = {f["name"]: f["family"] for f in plan["factors"]}
    sim = {r["id"]: r for r in json.loads((HERE / f"sim_v5_{task}{suffix}.json").read_text())}
    x, y, names = [], [], None
    for line in (HERE / f"suite_v5_{task}.jsonl").read_text().splitlines():
        c = json.loads(line)
        r = sim.get(f"{task}-{c['case_id']}")
        if c["status"] != "built" or r is None or not r.get("scripted"):
            continue
        random_pool = c["mode"] == "sweep" and c["labels"].get(c["varied"]) == "objects the planner did not group"
        if c["mode"] == "default" or random_pool or (not pool_only and c["mode"] == "sweep" and family[c["varied"]] in QUIET):
            names = sorted(p for p in r["policy"] if only is None or p in only)
            for p in names:
                x.append([fn(c["scene"]) for fn in FEATURES.values()])
                y.append(bool(r["policy"][p]))
    return np.array(x), np.array(y), names


def best_threshold(values, ok):
    """The threshold of one quantity that best separates failures: (chi-square, p, threshold, low side, high side)."""
    best = None
    for t in np.unique(np.quantile(values, np.linspace(0.05, 0.95, 37))):
        low = values <= t
        if low.sum() < MIN_SIDE or (~low).sum() < MIN_SIDE:
            continue
        counts = [[int(ok[low].sum()), int((~ok[low]).sum())], [int(ok[~low].sum()), int((~ok[~low]).sum())]]
        if 0 in (counts[0][0] + counts[1][0], counts[0][1] + counts[1][1]):
            continue
        chi, p = chi2_contingency(counts)[:2]
        if best is None or chi > best[0]:
            best = (float(chi), float(p), float(t), dict(n=int(low.sum()), percent=round(100 * float(ok[low].mean()), 1)), dict(n=int((~low).sum()), percent=round(100 * float(ok[~low].mean()), 1)))
    return best


def leaves(tree, names, ok_rate):
    t, out = tree.tree_, []

    def walk(node, rule):
        if t.feature[node] == _tree.TREE_UNDEFINED:
            n = int(t.n_node_samples[node])
            out.append(dict(rule=" and ".join(rule) or "all scenes", trials=n, percent=round(100 * float(t.value[node][0][1] / t.value[node][0].sum()), 1)))
            return
        name, cut = names[t.feature[node]], float(t.threshold[node])
        walk(t.children_left[node], rule + [f"{name} <= {cut:.1f}"])
        walk(t.children_right[node], rule + [f"{name} > {cut:.1f}"])

    walk(0, [])
    return sorted(out, key=lambda leaf: leaf["percent"])


def slices(task, suffix="", only=None, pool_only=False):
    x, y, policies = load(task, suffix, only, pool_only)
    names = list(FEATURES)
    scans = []
    for k, name in enumerate(names):
        got = best_threshold(x[:, k], y)
        if got and got[1] * len(names) < 0.001:          # corrected for the number of quantities tried
            chi, p, cut, low, high = got
            scans.append(dict(quantity=name, threshold=round(cut, 1), at_or_below=low, above=high, chi_square=round(chi, 1)))
    scans.sort(key=lambda s: -s["chi_square"])
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=MIN_SIDE, random_state=0).fit(x, y)
    result = dict(task=task, policies=policies, trials=int(len(y)), success_percent=round(100 * float(y.mean()), 1), one_quantity=scans, tree_leaves=leaves(tree, names, y.mean()))
    (HERE / f"slices_v5_{task}{suffix}{'_pool' if pool_only else ''}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def show(result):
    print(f"\n=== {result['task']} === {result['policies']}: {result['trials']} runs with no disturbance on scenes the scripted controller solves, success {result['success_percent']}%")
    print("one quantity at a time (only splits that chance does not explain):")
    for s in result["one_quantity"]:
        print(f"    {s['quantity']:42} <= {s['threshold']:6.1f}: {s['at_or_below']['percent']:5.1f}% (n {s['at_or_below']['n']:4})   above: {s['above']['percent']:5.1f}% (n {s['above']['n']:4})")
    if not result["one_quantity"]:
        print("    none")
    print("weakest regions of a small tree over all quantities:")
    for leaf in result["tree_leaves"][:4]:
        print(f"    {leaf['percent']:5.1f}% of {leaf['trials']:4} runs where {leaf['rule']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", default=["marker_in_mug", "spoon_on_plate"])
    ap.add_argument("--suffix", default="")
    ap.add_argument("--policies", default="")
    ap.add_argument("--pool-only", action="store_true", help="use only the pool with nothing changed and the random pool of objects, none of the planner's groups")
    args = ap.parse_args()
    for name in args.tasks:
        show(slices(name, args.suffix, set(args.policies.split(",")) if args.policies else None, args.pool_only))
