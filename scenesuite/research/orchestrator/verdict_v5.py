"""Verdict per condition for the v5 suites: is a low success rate the policy's own weakness, or a limit any careful
controller shares?

For every non-default level of every factor: the policies' success within the team's time limit and with more time,
the scripted controller's (perfect information), the reference controller's (the case's own conditions), what the
knock really did, and a verdict from the scene-by-scene comparison of policy and reference:

  no effect            the policies do as well as with nothing changed (within 5 points, or within chance at 0.001)
  policy weakness      the policies drop and the reference shares less than a third of the drop
  slow, not wrong      as above, and at least half of the failures succeed when given more time
  shared limit         the reference shares at least two thirds of the drop: nobody could do much better
  mixed                in between
  no reference         the reference is unknown for most scenes of the cell
The shared part of a drop is the reference's drop from its rate with nothing changed, divided by the policies' drop
from theirs (between 0 and 1). A cell where the reference drops and the policies beat it by more than chance is also
marked "copes better".

    python3 orchestrator/verdict_v5.py [--suffix _name] [marker_in_mug spoon_on_plate]

Reads results/plan_v5_<task>.json, suite_v5_<task>.jsonl and sim_v5_<task><suffix>.json; writes
results/verdict_v5_<task><suffix>.json. `--policies a,b` restricts the table to those policies.
"""
import argparse
import collections
import json
import math
import statistics
from pathlib import Path

from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent / "results"
NO_EFFECT_POINTS, ALPHA, ALPHA_PAIR, SHARED, OWN = 5.0, 0.001, 0.01, 2 / 3, 1 / 3
DIRECTION = {"obs_bias_m": "obs_bias_deg", "calibration_offset_m": "calibration_deg"}          # settings whose error has a direction in the table plane


def wilson(wins, n, z=1.96):
    if not n:
        return None
    p, d = wins / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    centre = (p + z * z / (2 * n)) / d
    return [round(100 * max(0.0, centre - half), 1), round(100 * min(1.0, centre + half), 1)]


def pct(wins, n):
    return round(100 * wins / n, 1) if n else None


def below(wins, n, other_wins, other_n, alpha):
    """True when wins/n is lower than other_wins/other_n by more than chance."""
    return bool(n and other_n and wins / n < other_wins / other_n and fisher_exact([[wins, n - wins], [other_wins, other_n - other_wins]])[1] < alpha)


def cell(rows, policies, default):
    """Numbers and verdict for one group of scene rows (settled scenes only); `default` is the cell of the pool with
    nothing changed, or None when this is that pool."""
    rows = [r for r in rows if r.get("stage3")]
    n, trials = len(rows), len(rows) * len(policies)
    ok = lambda r, p: bool(r["policy"].get(p))  # noqa: E731
    later = lambda r, p: ok(r, p) or bool(r.get("more_time", {}).get(p))  # noqa: E731
    wins = sum(ok(r, p) for r in rows for p in policies)
    slow = sum(later(r, p) and not ok(r, p) for r in rows for p in policies)
    known = [r for r in rows if r.get("reference") is not None]
    ref_wins = sum(bool(r["reference"]) for r in known)
    own = sum(r["reference"] and not ok(r, p) for r in known for p in policies)          # the reference solves the scene, the policy does not
    out = dict(scenes=n, trials=trials, wins=wins, policy_percent=pct(wins, trials), policy_interval=wilson(wins, trials),
               by_policy={p: pct(sum(ok(r, p) for r in rows), n) for p in policies}, with_more_time_percent=pct(wins + slow, trials),
               scripted_percent=pct(sum(bool(r.get("scripted")) for r in rows), n), reference_percent=pct(ref_wins, len(known)), reference_wins=ref_wins,
               reference_known=len(known), reference_unknown=n - len(known), failures=trials - wins, failures_where_reference_solves=own, failures_that_pass_with_more_time=slow)
    knocks = [r["knock"] for r in rows if r.get("knock")]
    if knocks:
        out["knock"] = dict(fell_over_percent=pct(sum(k["fell_over"] for k in knocks), len(knocks)), moved_cm_median=round(100 * statistics.median(k["moved_m"] for k in knocks), 1))
    if default is None or not trials:
        return dict(out, verdict="pool with nothing changed" if trials else "no scenes", copes_better=False)
    policy_hit = below(wins, trials, default["wins"], default["trials"], ALPHA) and out["policy_percent"] < default["policy_percent"] - NO_EFFECT_POINTS
    shared = None
    if policy_hit and known:
        shared = min(1.0, max(0.0, (default["reference_percent"] - out["reference_percent"]) / (default["policy_percent"] - out["policy_percent"])))
    if not policy_hit:
        verdict = "no effect"
    elif len(known) < n / 2:
        verdict = "no reference"
    elif shared >= SHARED:
        verdict = "shared limit"
    elif shared > OWN:
        verdict = "mixed"
    else:
        verdict = "slow, not wrong" if slow >= 0.5 * (trials - wins) else "policy weakness"
    reference_hit = below(ref_wins, len(known), default["reference_wins"], default["reference_known"], ALPHA)
    return dict(out, verdict=verdict, shared_percent=None if shared is None else round(100 * shared), copes_better=reference_hit and below(ref_wins, len(known), wins, trials, ALPHA_PAIR))


def table(task, suffix="", only=None):
    plan = json.loads((HERE / f"plan_v5_{task}.json").read_text())["plan"]
    suite = [json.loads(line) for line in (HERE / f"suite_v5_{task}.jsonl").read_text().splitlines() if line.strip()]
    sim = {r["id"]: r for r in json.loads((HERE / f"sim_v5_{task}{suffix}.json").read_text())}
    policies = sorted({p for r in sim.values() for p in r.get("policy", {})})
    policies = [p for p in policies if only is None or p in only]
    rows = lambda cases: [sim[f"{task}-{c['case_id']}"] for c in cases if c["status"] == "built" and f"{task}-{c['case_id']}" in sim]  # noqa: E731
    default = cell(rows([c for c in suite if c["mode"] == "default"]), policies, None)
    result = dict(task=task, policies=policies, default=default, factors=[])
    rate = {}
    for f in plan["factors"]:
        levels = []
        for i, level in enumerate(f["levels"]):
            if i == f["default_level"]:
                continue
            own = [c for c in suite if c["mode"] == "sweep" and c["varied"] == f["name"] and c["levels"][f["name"]] == i]
            got = cell(rows(own), policies, default)
            if f.get("sets") in DIRECTION:          # a wrong position matters differently along and across the direction the fingers close in
                along = lambda c, key=DIRECTION[f["sets"]]: abs(math.cos(math.radians(c["sim"][key] - c["scene"]["yaw_deg"] - 90))) >= math.cos(math.radians(45))  # noqa: E731
                got["by_direction"] = {"error along the fingers' closing direction": cell(rows([c for c in own if c["status"] == "built" and along(c)]), policies, default),
                                       "error across it": cell(rows([c for c in own if c["status"] == "built" and not along(c)]), policies, default)}
            rate[(f["name"], i)] = (got["policy_percent"] or 0.0) / 100
            levels.append(dict(label=level["label"], value=level.get("value"), **got))
        result["factors"].append(dict(name=f["name"], family=f["family"], source=f["source"], sets=f.get("sets"), levels=levels))
    pairs = [c for c in suite if c["mode"] == "pair" and c["status"] == "built" and f"{task}-{c['case_id']}" in sim and sim[f"{task}-{c['case_id']}"].get("stage3")]
    by_factor = collections.defaultdict(lambda: [0.0, 0.0, 0])
    predicted = actual = 0.0
    for c in pairs:
        r = sim[f"{task}-{c['case_id']}"]
        guess = math.prod(rate.get((name, c["levels"][name]), 1.0) for name in c["pair"])
        got = sum(bool(r["policy"].get(p)) for p in policies) / len(policies)
        predicted, actual = predicted + guess, actual + got
        for name in c["pair"]:
            by_factor[name][0] += guess
            by_factor[name][1] += got
            by_factor[name][2] += 1
    result["pairs"] = dict(scenes=len(pairs), predicted_percent=pct(predicted, len(pairs)), actual_percent=pct(actual, len(pairs)),
                           whole=cell([sim[f"{task}-{c['case_id']}"] for c in pairs], policies, default),
                           by_factor={name: dict(scenes=n, predicted_percent=pct(g, n), actual_percent=pct(a, n), gap_points=round(100 * (a - g) / n, 1))
                                      for name, (g, a, n) in sorted(by_factor.items(), key=lambda kv: (kv[1][1] - kv[1][0]) / kv[1][2])})
    (HERE / f"verdict_v5_{task}{suffix}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def show(result):
    d = result["default"]
    print(f"\n=== {result['task']} === policies {result['policies']}; nothing changed: {d['scenes']} scenes, policies {d['policy_percent']}%, scripted {d['scripted_percent']}%")
    print(f"{'factor / level':52} {'n':>3} {'policy':>7} {'+time':>6} {'script':>7} {'ref':>6} {'shared':>7}  verdict")
    for f in result["factors"]:
        print(f"[{f['source']}] {f['name']}" + (f" ({f['sets']})" if f.get("sets") else ""))
        for lv in f["levels"]:
            num = lambda v: "   n/a" if v is None else f"{v:6.1f}"  # noqa: E731
            knock = f"  fell over {lv['knock']['fell_over_percent']}%, moved {lv['knock']['moved_cm_median']} cm" if lv.get("knock") else ""
            unknown = f"  (reference unknown in {lv['reference_unknown']})" if lv["reference_unknown"] else ""
            print(f"    {lv['label'][:48]:48} {lv['scenes']:3} {num(lv['policy_percent'])}% {num(lv['with_more_time_percent'])} {num(lv['scripted_percent'])} {num(lv['reference_percent'])} "
                  f"{'      .' if lv.get('shared_percent') is None else format(lv['shared_percent'], '6d') + '%'}  {lv['verdict'] if lv['verdict'] != 'no effect' else '.'}{'  [copes better than the reference]' if lv['copes_better'] else ''}{knock}{unknown}")
            for where, part in (lv.get("by_direction") or {}).items():
                if lv["verdict"] != "no effect" and part["trials"]:
                    print(f"        {where[:44]:44} {part['scenes']:3} {num(part['policy_percent'])}% {num(part['with_more_time_percent'])} {num(part['scripted_percent'])} {num(part['reference_percent'])} "
                          f"{'      .' if part.get('shared_percent') is None else format(part['shared_percent'], '6d') + '%'}  {part['verdict']}")
    p = result["pairs"]
    print(f"two factors at once: {p['scenes']} scenes, predicted from the single cells {p['predicted_percent']}%, measured {p['actual_percent']}%, reference {p['whole']['reference_percent']}%; "
          f"{p['whole']['failures_where_reference_solves']} of the {p['whole']['failures']} failures are in scenes the reference solves")
    worst = [(k, v) for k, v in p["by_factor"].items() if v["gap_points"] <= -8][:6]
    print("  factors whose pairs fall furthest below the prediction: " + ("; ".join(f"{k} {v['actual_percent']}% against {v['predicted_percent']}% (n {v['scenes']})" for k, v in worst) or "none by 8 points or more"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", default=["marker_in_mug", "spoon_on_plate"])
    ap.add_argument("--suffix", default="")
    ap.add_argument("--policies", default="")
    args = ap.parse_args()
    for name in args.tasks:
        show(table(name, args.suffix, set(args.policies.split(",")) if args.policies else None))
