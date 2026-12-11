"""Blind test of the v5 suites: does the suite find a weakness that was planted in a policy, without being told?

Protocol, fixed on 2026-12-10 before any planted policy was trained or scored:
- The suites (suite_v5_*.jsonl), the verdict rule (verdict_v5.py) and the weak-region search (slices_v5.py) are
  frozen as they are.
- Training pile: the team's training split of the scenes the tuned Gemma model wrote, layouts redrawn by the team's
  sampler, the scripted arm recorded (modal_blind.py::pile). The team's training code, unchanged.
- Two control policies (seeds 0 and 1) are trained on every recorded scene.
- HOLES planted policies (seed 0): for each, code draws (seed HOLE_SEED) one of the eleven quantities a policy reads at
  the start, without replacement, and a side (low or high), and leaves out of training every scene on that side of
  the quantity's 30th or 70th percentile. Nothing else differs from the controls.
- Every policy runs both suites. For each planted policy and task the weak-region search runs on the undisturbed
  scenes both controls solve, so what it finds is the planted policy's own; the search's own rule decides what is
  more than chance.
- Result per planted policy:
    found and named     in at least one task the search's first-ranked quantity is the planted one and its weaker
                        side is the planted side
    flagged, not named  not named, but in at least one task the planted policy fails at least 10% of the undisturbed
                        scenes both controls solve
    missed              neither
  Also reported: the planted quantity's rank and the threshold found against the true one, the same search without
  the controls' help (every undisturbed scene the scripted controller solves), and false alarms (what the search
  reports for one control on the scenes the other control solves).

    python3 orchestrator/blind_v5.py draw       # after modal_blind.py::table; writes results/blind_v5_holes.json
    python3 orchestrator/blind_v5.py score      # after the suites ran with --weights of every job; writes results/blind_v5_score.json
    python3 orchestrator/blind_v5.py broad      # the same search on the team's second neutral test; writes results/blind_v5_broad.json
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slices_v5 as S  # noqa: E402
from scene_quantities import FEATURES  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
NEUTRAL = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private/scenespec/policy/neutral2_v0.jsonl")
HOLE_SEED, HOLES, TAIL = 20261212, 6, 30
CANDIDATES = [name for name in FEATURES if "robot base" not in name]
TASKS = ("marker_in_mug", "spoon_on_plate")
CONTROLS = ("blind_control_s0", "blind_control_s1")
FLAG_SHARE = 0.10


def draw():
    pile = json.loads((HERE / "blind_v5_pile.json").read_text())
    rng = random.Random(HOLE_SEED)
    jobs = [dict(name=name, seed=seed, drop=[]) for seed, name in enumerate(CONTROLS)]
    holes = []
    for k, quantity in enumerate(rng.sample(CANDIDATES, HOLES), start=1):
        side = rng.choice(["low", "high"])
        values = np.array([row[quantity] for row in pile.values()])
        threshold = float(np.percentile(values, TAIL if side == "low" else 100 - TAIL))
        drop = sorted(i for i, row in pile.items() if (row[quantity] <= threshold if side == "low" else row[quantity] >= threshold))
        holes.append(dict(name=f"blind_hole{k}", quantity=quantity, side=side, threshold=round(threshold, 3), left_out=len(drop), left_out_percent=round(100 * len(drop) / len(pile), 1),
                          relations_left={rel: sum(row["relation"] == rel and i not in set(drop) for i, row in pile.items()) for rel in ("in", "on")}))
        jobs.append(dict(name=f"blind_hole{k}", seed=0, drop=drop))
    (HERE / "blind_v5_holes.json").write_text(json.dumps(dict(hole_seed=HOLE_SEED, recorded_scenes=len(pile), holes=holes, jobs=jobs)) + "\n")
    for h in holes:
        print({k: v for k, v in h.items()})


def undisturbed(task):
    """(cases, rows) of the undisturbed scenes the scripted controller solves, in suite order."""
    plan = json.loads((HERE / f"plan_v5_{task}.json").read_text())["plan"]
    family = {f["name"]: f["family"] for f in plan["factors"]}
    sim = {r["id"]: r for r in json.loads((HERE / f"sim_v5_{task}_blind.json").read_text())}
    cases, rows = [], []
    for line in (HERE / f"suite_v5_{task}.jsonl").read_text().splitlines():
        c = json.loads(line)
        r = sim.get(f"{task}-{c['case_id']}")
        if c["status"] == "built" and r is not None and r.get("scripted") and (c["mode"] == "default" or (c["mode"] == "sweep" and family[c["varied"]] in S.QUIET)):
            cases.append(c)
            rows.append(r)
    return cases, rows


def search(x, ok):
    """The search's one-quantity findings, first-ranked first: [{quantity, threshold, weaker side, rates}]."""
    names, found = list(FEATURES), []
    if len(ok) < 2 * S.MIN_SIDE or ok.all() or not ok.any():
        return found
    for k, name in enumerate(names):
        got = S.best_threshold(x[:, k], ok)
        if got and got[1] * len(names) < 0.001:
            chi, _, cut, low, high = got
            found.append(dict(quantity=name, threshold=round(cut, 1), weaker_side="low" if low["percent"] < high["percent"] else "high", at_or_below=low, above=high, chi_square=round(chi, 1)))
    return sorted(found, key=lambda f: -f["chi_square"])


def score():
    holes = json.loads((HERE / "blind_v5_holes.json").read_text())["holes"]
    data = {}
    for task in TASKS:
        cases, rows = undisturbed(task)
        x = np.array([[fn(c["scene"]) for fn in FEATURES.values()] for c in cases])
        data[task] = (x, rows)
    result = dict(controls={}, false_alarms={}, holes=[])
    for task, (x, rows) in data.items():
        result["controls"][task] = {p: round(100 * float(np.mean([bool(r["policy"].get(p)) for r in rows])), 1) for p in CONTROLS}
        for a, b in (CONTROLS, CONTROLS[::-1]):
            base = np.array([bool(r["policy"].get(a)) for r in rows])
            result["false_alarms"][f"{task}: {b} on scenes {a} solves"] = search(x[base], np.array([bool(r["policy"].get(b)) for r in rows])[base])
    for h in holes:
        entry = dict(h, tasks={})
        named = flagged = False
        for task, (x, rows) in data.items():
            base = np.array([all(bool(r["policy"].get(p)) for p in CONTROLS) for r in rows])
            ok = np.array([bool(r["policy"].get(h["name"])) for r in rows])
            found, plain = search(x[base], ok[base]), search(x, ok)
            rank = next((k + 1 for k, f in enumerate(found) if f["quantity"] == h["quantity"]), None)
            plain_rank = next((k + 1 for k, f in enumerate(plain) if f["quantity"] == h["quantity"]), None)
            first = found[0] if found else None
            is_named = bool(first and first["quantity"] == h["quantity"] and first["weaker_side"] == h["side"])
            fails = round(100 * float(1 - ok[base].mean()), 1) if base.any() else None
            in_hole = np.array([(v <= h["threshold"] if h["side"] == "low" else v >= h["threshold"]) for v in x[:, list(FEATURES).index(h["quantity"])]])
            entry["tasks"][task] = dict(scenes_both_controls_solve=int(base.sum()), of_them_inside_the_planted_region=int((base & in_hole).sum()), planted_policy_fails_percent=fails,
                                        fails_inside_region_percent=round(100 * float(1 - ok[base & in_hole].mean()), 1) if (base & in_hole).any() else None,
                                        fails_outside_region_percent=round(100 * float(1 - ok[base & ~in_hole].mean()), 1) if (base & ~in_hole).any() else None,
                                        first_ranked=first, named=is_named, rank_of_planted=rank, quantities_reported=[f["quantity"] for f in found],
                                        without_controls=dict(rank_of_planted=plain_rank, first=plain[0]["quantity"] if plain else None,
                                                              found=next((f for f in plain if f["quantity"] == h["quantity"]), None)))
            named |= is_named
            flagged |= fails is not None and fails >= 100 * FLAG_SHARE
        entry["result"] = "found and named" if named else ("flagged, not named" if flagged else "missed")
        result["holes"].append(entry)
    (HERE / "blind_v5_score.json").write_text(json.dumps(result, indent=1) + "\n")
    print("controls on undisturbed scenes the scripted controller solves:", result["controls"])
    print("false alarms:", {k: [f["quantity"] for f in v] for k, v in result["false_alarms"].items()})
    for e in result["holes"]:
        print(f"\n{e['name']}: left out of training: {e['quantity']} {'<=' if e['side'] == 'low' else '>='} {e['threshold']} ({e['left_out_percent']}% of scenes)  ->  {e['result'].upper()}")
        for task, t in e["tasks"].items():
            f = t["first_ranked"]
            first = f"{f['quantity']} {'<=' if f['weaker_side'] == 'low' else '>'} {f['threshold']} ({f['at_or_below']['percent']}% at or below, {f['above']['percent']}% above)" if f else "nothing"
            print(f"   {task:15} fails {t['planted_policy_fails_percent']}% of {t['scenes_both_controls_solve']} control-solved scenes (inside the region {t['fails_inside_region_percent']}% of "
                  f"{t['of_them_inside_the_planted_region']}, outside {t['fails_outside_region_percent']}%); first-ranked: {first}; planted quantity's rank {t['rank_of_planted']}; "
                  f"without controls: rank {t['without_controls']['rank_of_planted']}, first {t['without_controls']['first']}")


def broad():
    """Not part of the protocol above; added before any planted policy was scored. The same search on a broad pool:
    the team's second neutral test (500 scenes, each a different object and one of 18 kinds of target), where the
    target's size and height vary from scene to scene as they cannot inside one task."""
    from scene_quantities import from_spec  # noqa: PLC0415

    holes = json.loads((HERE / "blind_v5_holes.json").read_text())["holes"]
    scenes = {r["id"]: r for r in (json.loads(line) for line in NEUTRAL.read_text().splitlines() if line.strip())}
    rows = [r for r in json.loads((HERE / "sim_v5_neutral2_blind.json").read_text()) if r.get("scripted")]
    x = np.array([[fn(from_spec(scenes[r["id"]]["spec"])) for fn in FEATURES.values()] for r in rows])
    base = np.array([all(bool(r["policy"].get(p)) for p in CONTROLS) for r in rows])
    out = dict(scenes_the_scripted_controller_solves=len(rows), controls={p: round(100 * float(np.mean([bool(r["policy"].get(p)) for r in rows])), 1) for p in CONTROLS},
               both_controls_solve=int(base.sum()), holes=[])
    print("broad pool:", {k: v for k, v in out.items() if k != "holes"})
    for h in holes:
        ok = np.array([bool(r["policy"].get(h["name"])) for r in rows])
        found, plain = search(x[base], ok[base]), search(x, ok)
        first = found[0] if found else None
        named = bool(first and first["quantity"] == h["quantity"] and first["weaker_side"] == h["side"])
        out["holes"].append(dict(name=h["name"], quantity=h["quantity"], side=h["side"], threshold=h["threshold"], fails_percent=round(100 * float(1 - ok[base].mean()), 1), first_ranked=first,
                                 named=named, rank_of_planted=next((k + 1 for k, f in enumerate(found) if f["quantity"] == h["quantity"]), None), quantities_reported=[f["quantity"] for f in found],
                                 without_controls_rank=next((k + 1 for k, f in enumerate(plain) if f["quantity"] == h["quantity"]), None), without_controls_first=plain[0]["quantity"] if plain else None))
        e = out["holes"][-1]
        print(f"   {h['name']}: {h['quantity']} {'<=' if h['side'] == 'low' else '>='} {h['threshold']}: fails {e['fails_percent']}% of control-solved scenes; first-ranked "
              + (f"{first['quantity']} {'<=' if first['weaker_side'] == 'low' else '>'} {first['threshold']} ({first['at_or_below']['percent']}% / {first['above']['percent']}%)" if first else "nothing")
              + f"; named {named}; planted rank {e['rank_of_planted']}; without controls: rank {e['without_controls_rank']}, first {e['without_controls_first']}")
    (HERE / "blind_v5_broad.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"draw": draw, "score": score, "broad": broad}[sys.argv[1]]()
