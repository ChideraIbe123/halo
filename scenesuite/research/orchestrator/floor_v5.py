"""Second blind test of the v5 suites: a noise floor from training seed, a second seed for every planted policy, the
five quantities the first test did not plant, and a broad pool. The rule is in floor_rule_v5.py; this file is the
steps around it.

    python3 orchestrator/floor_v5.py check       # the rule on made-up outcomes with a known planting; reads no planted policy
    python3 orchestrator/floor_v5.py freeze      # records the rule file's hash and the time, before training
    python3 orchestrator/floor_v5.py draw        # the five new plantings and the training jobs -> results/floor_v5_holes.json, floor_v5_jobs.json
    python3 orchestrator/floor_v5.py scenes      # results/scenes_v5_broad.jsonl and scenes_v5_<task>_quiet.jsonl
    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_blind.py::train --jobs orchestrator/results/floor_v5_jobs.json
    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_sim_v4.py::main --no-more-time --weights <all 32> --scenes orchestrator/results/scenes_v5_broad.jsonl --out orchestrator/results/sim_v5_broad_floor.json
    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_sim_v4.py::main --no-more-time --weights <the 24 new> --scenes orchestrator/results/scenes_v5_<task>_quiet.jsonl --out orchestrator/results/sim_v5_<task>_floor.json
    python3 orchestrator/floor_v5.py names       # the two --weights lists
    python3 orchestrator/floor_v5.py score       # results/floor_v5_score.json
"""
import collections
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blind_v5 as B1  # noqa: E402
import floor_rule_v5 as R  # noqa: E402
import slices_v5 as S  # noqa: E402
from scene_quantities import FEATURES, from_spec  # noqa: E402

HERE = Path(__file__).resolve().parent / "results"
TEAM = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private/scenespec/policy")
NEUTRAL = (TEAM / "neutral_v0.jsonl", TEAM / "neutral2_v0.jsonl")
FIRST = list(B1.CONTROLS) + [f"blind_hole{k}" for k in range(1, 7)]          # the eight policies of the first test
RULE = Path(__file__).resolve().parent / "floor_rule_v5.py"


def rule_hash():
    return hashlib.sha256(RULE.read_bytes()).hexdigest()


def freeze():
    record = dict(rule_file=RULE.name, sha256=rule_hash(), frozen_at_utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                  note="written before any policy of the second test was trained; `score` compares the rule file with this hash")
    (HERE / "floor_v5_protocol.json").write_text(json.dumps(record, indent=1) + "\n")
    print(record)


def draw():
    first = json.loads((HERE / "blind_v5_holes.json").read_text())
    pile = json.loads((HERE / "blind_v5_pile.json").read_text())
    drops = {j["name"]: j["drop"] for j in first["jobs"]}
    holes = [dict(h, seeds=[h["name"], f"{h['name']}_s1"], first_test=True) for h in first["holes"]]
    jobs = [dict(name=name, seed=seed, drop=[]) for seed, name in enumerate(R.NORMALS) if name not in B1.CONTROLS]
    jobs += [dict(name=f"{h['name']}_s1", seed=1, drop=drops[h["name"]]) for h in first["holes"]]
    rng = random.Random(R.HOLE_SEED_2)
    left_over = [q for q in B1.CANDIDATES if q not in {h["quantity"] for h in first["holes"]}]
    for k, quantity in enumerate(left_over, start=len(first["holes"]) + 1):
        side = rng.choice(["low", "high"])
        values = np.array([row[quantity] for row in pile.values()])
        threshold = float(np.percentile(values, B1.TAIL if side == "low" else 100 - B1.TAIL))
        drop = sorted(i for i, row in pile.items() if (row[quantity] <= threshold if side == "low" else row[quantity] >= threshold))
        gone = set(drop)
        holes.append(dict(name=f"blind_hole{k}", quantity=quantity, side=side, threshold=round(threshold, 3), left_out=len(drop), left_out_percent=round(100 * len(drop) / len(pile), 1),
                          relations_left={rel: sum(row["relation"] == rel and i not in gone for i, row in pile.items()) for rel in ("in", "on")},
                          seeds=[f"blind_hole{k}", f"blind_hole{k}_s1"], first_test=False))
        jobs += [dict(name=f"blind_hole{k}", seed=0, drop=drop), dict(name=f"blind_hole{k}_s1", seed=1, drop=drop)]
    (HERE / "floor_v5_holes.json").write_text(json.dumps(dict(hole_seed=R.HOLE_SEED_2, recorded_scenes=len(pile), holes=holes)) + "\n")
    (HERE / "floor_v5_jobs.json").write_text(json.dumps(dict(jobs=jobs)) + "\n")
    for h in holes:
        print({k: v for k, v in h.items()})
    print("training jobs:", [(j["name"], j["seed"], len(j["drop"])) for j in jobs])


def everyone():
    holes = json.loads((HERE / "floor_v5_holes.json").read_text())["holes"]
    return R.NORMALS + [p for h in holes for p in h["seeds"]]


def names():
    print("all:", ",".join(everyone()))
    print("new:", ",".join(p for p in everyone() if p not in FIRST))


def quiet_cases(task):
    """The built cases of a suite with no disturbance: nothing changed, the planner's scene factors and object groups, the random pool."""
    plan = json.loads((HERE / f"plan_v5_{task}.json").read_text())["plan"]
    family = {f["name"]: f["family"] for f in plan["factors"]}
    cases = (json.loads(line) for line in (HERE / f"suite_v5_{task}.jsonl").read_text().splitlines() if line.strip())
    return [c for c in cases if c["status"] == "built" and (c["mode"] == "default" or (c["mode"] == "sweep" and family[c["varied"]] in S.QUIET))]


def neutral_rows():
    return [json.loads(line) for path in NEUTRAL for line in path.read_text().splitlines() if line.strip()]


def scenes():
    broad = [dict(id=r["id"], spec=r["spec"], relation=r["contract"]["relation"]) for r in neutral_rows()]
    (HERE / "scenes_v5_broad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in broad))
    print("broad:", len(broad), "scenes,", len({r["id"] for r in broad}), "distinct ids")
    for task in B1.TASKS:
        keep = {f"{task}-{c['case_id']}" for c in quiet_cases(task)}
        chosen = [line for line in (HERE / f"scenes_v5_{task}.jsonl").read_text().splitlines() if line.strip() and json.loads(line)["id"] in keep]
        assert len(chosen) == len(keep), (task, len(chosen), len(keep))
        assert all(not (set(json.loads(line).get("sim") or {}) - {"seed"}) for line in chosen), "an undisturbed scene carries a simulator setting"
        (HERE / f"scenes_v5_{task}_quiet.jsonl").write_text("".join(line + "\n" for line in chosen))
        print(f"{task}: {len(chosen)} undisturbed scenes")


def load(need_new=True):
    """{pool: Pool} over the scenes the scripted controller solves. Suite pools join the first test's rows (eight
    policies, whole suites) with the second test's (the new policies, undisturbed scenes only)."""
    pools = {}
    for task in B1.TASKS:
        old = {r["id"]: r for r in json.loads((HERE / f"sim_v5_{task}_blind.json").read_text())}
        path = HERE / f"sim_v5_{task}_floor.json"
        new = {r["id"]: r for r in json.loads(path.read_text())} if path.exists() else None
        assert new is not None or not need_new, f"{path.name} is missing"
        x, wins = [], collections.defaultdict(list)
        for c in quiet_cases(task):
            key = f"{task}-{c['case_id']}"
            a, b = old[key], (new[key] if new is not None else None)
            assert b is None or (bool(a.get("stage3")), bool(a.get("scripted"))) == (bool(b.get("stage3")), bool(b.get("scripted"))), f"{key}: the two runs disagree on the scene itself"
            if not a.get("scripted"):
                continue
            x.append([fn(c["scene"]) for fn in FEATURES.values()])
            for p, v in dict(a["policy"], **(b["policy"] if b else {})).items():
                wins[p].append(bool(v))
        pools[task] = R.Pool(np.array(x), {p: np.array(v) for p, v in wins.items()})
    path = HERE / "sim_v5_broad_floor.json"
    if path.exists():
        spec = {r["id"]: r["spec"] for r in neutral_rows()}
        rows = [r for r in json.loads(path.read_text()) if r.get("scripted")]
        pools["broad"] = R.Pool(np.array([[fn(from_spec(spec[r["id"]])) for fn in FEATURES.values()] for r in rows]), {p: np.array([bool(r["policy"][p]) for r in rows]) for p in rows[0]["policy"]})
    else:
        assert not need_new, f"{path.name} is missing"
    return pools


def check():
    """The rule's mechanics on made-up outcomes over the real scenes of each pool; no planted policy's outcome is read.
    Made-up world: every policy solves a scene with 95% chance, 35% when the object is lower than 2 cm (a weakness all
    share); a planted pair's chance is multiplied by 0.4 inside its region (the top or bottom 30% of one quantity)."""
    rng = np.random.default_rng(0)
    real = load(need_new=False)
    feats = {name: pool.x for name, pool in real.items()}
    feats["broad"] = np.array([[fn(from_spec(r["spec"])) for fn in FEATURES.values()] for r in neutral_rows()])
    for name, x in feats.items():
        chance = np.where(x[:, 0] < 2.0, 0.35, 0.95)
        wins = {c: rng.random(len(x)) < chance for c in R.NORMALS}
        named = flagged = 0
        lines = []
        for k, quantity in enumerate(B1.CANDIDATES):
            column, side = x[:, R.NAMES.index(quantity)], ("low", "high")[k % 2]
            cut = float(np.percentile(column, 30 if side == "low" else 70))
            inside = column <= cut if side == "low" else column >= cut
            for seed in ("fake_a", "fake_b"):
                wins[seed] = rng.random(len(x)) < chance * np.where(inside, 0.4, 1.0)
            pool = R.Pool(x, wins)
            floor = R.floor_of(R.null_values(pool, R.NORMALS, 2))
            found = pool.findings(["fake_a", "fake_b"], R.NORMALS, floor)
            hole = dict(quantity=quantity, side=side)
            named += R.is_named(found, hole)
            flagged += bool(found)
            lines.append(f"      {quantity[:38]:38} {side:4} inside {int(inside.sum()):4}: " + (f"first {found[0]['quantity'][:30]} {found[0]['weaker_side']} at {found[0]['threshold']} z {found[0]['z']}" if found else "nothing above the floor"))
        wins["fake_a"], wins["fake_b"] = rng.random(len(x)) < chance, rng.random(len(x)) < chance          # a pair with nothing planted
        pool = R.Pool(x, wins)
        pairs, singles = R.null_values(pool, R.NORMALS, 2), R.null_values(pool, R.NORMALS, 1)
        alarms = [a for a in R.false_alarms(pool, R.NORMALS, 2) if a[2]]
        print(f"\n{name}: {len(x)} scenes, {len(pool.which)} thresholds; made-up normal pairs' largest |z|: mean {np.mean(pairs):.2f}, max {np.max(pairs):.2f}, floor {R.floor_of(pairs):.2f}"
              f" (one policy: mean {np.mean(singles):.2f}, floor {R.floor_of(singles):.2f})")
        print(f"   planted in each of {len(B1.CANDIDATES)} quantities: named {named}, something above the floor {flagged}; a pair with nothing planted: "
              f"{len(pool.findings(['fake_a', 'fake_b'], R.NORMALS, R.floor_of(pairs)))} findings; false alarms among the 45 made-up normal pairs: {len(alarms)}")
        print("\n".join(lines))
    print("\nreal outcomes, normal policies only (the two that exist): each against the other, largest |z| per pool:",
          {name: [round(pool.top([a], [b]), 2) for a, b in (B1.CONTROLS, B1.CONTROLS[::-1])] for name, pool in real.items()})


def same():
    """The eight policies of the first test on the second neutral test: is every outcome of the new run the one of the first run?"""
    old = {r["id"]: r for r in json.loads((HERE / "sim_v5_neutral2_blind.json").read_text())}
    new = {r["id"]: r for r in json.loads((HERE / "sim_v5_broad_floor.json").read_text())}
    pairs = [(bool(old[i].get("scripted")), bool(new[i].get("scripted"))) for i in old] + [(bool(old[i].get("policy", {}).get(p)), bool(new[i].get("policy", {}).get(p))) for i in old for p in FIRST]
    print(f"outcomes run twice, in two separate runs: {len(pairs)}; identical: {sum(a == b for a, b in pairs)}")


def region(pool, hole):
    column = pool.x[:, R.NAMES.index(hole["quantity"])]
    return column <= hole["threshold"] if hole["side"] == "low" else column >= hole["threshold"]


def brief(found):
    if not found:
        return "nothing above the floor"
    f = found[0]
    weak, rest = (f["at_or_below"], f["above"]) if f["weaker_side"] == "low" else (f["above"], f["at_or_below"])
    return (f"{f['quantity']} {'<=' if f['weaker_side'] == 'low' else '>'} {f['threshold']}: {weak['subject_percent']}% against {weak['normal_percent']}% for normal policies (n {weak['n']}); "
            f"elsewhere {rest['subject_percent']}% against {rest['normal_percent']}%; z {f['z']}")


def score():
    frozen = json.loads((HERE / "floor_v5_protocol.json").read_text())
    holes = json.loads((HERE / "floor_v5_holes.json").read_text())["holes"]
    pools = load()
    out = dict(rule_sha256=rule_hash(), rule_unchanged_since_freeze=rule_hash() == frozen["sha256"], frozen_at_utc=frozen["frozen_at_utc"], pools={}, false_alarms={}, first_rule_false_alarms={}, holes=[])
    print(f"rule file unchanged since the freeze of {frozen['frozen_at_utc']} UTC: {out['rule_unchanged_since_freeze']}")
    floors = {}
    for name, pool in pools.items():
        assert all(p in pool.wins for p in everyone()), f"{name}: a policy has no outcomes"
        pairs, singles = R.null_values(pool, R.NORMALS, 2), R.null_values(pool, R.NORMALS, 1)
        floors[name] = (R.floor_of(pairs), R.floor_of(singles))
        normal = [round(100 * float(pool.wins[c].mean()), 1) for c in R.NORMALS]
        out["pools"][name] = dict(scenes_the_scripted_controller_solves=pool.n, thresholds_tried=len(pool.which), normal_policies_percent=normal,
                                  two_seed_floor=round(floors[name][0], 2), two_seed_values=dict(mean=round(float(np.mean(pairs)), 2), max=round(float(np.max(pairs)), 2)),
                                  one_seed_floor=round(floors[name][1], 2), one_seed_values=dict(mean=round(float(np.mean(singles)), 2), max=round(float(np.max(singles)), 2)))
        print(f"\n{name}: {pool.n} scenes; ten normal policies solve {min(normal)}% to {max(normal)}% (mean {np.mean(normal):.1f}); floor for two seeds {floors[name][0]:.2f} "
              f"(normal pairs: mean {np.mean(pairs):.2f}, max {np.max(pairs):.2f}); for one seed {floors[name][1]:.2f} (max {np.max(singles):.2f})")
        for size, label in ((2, "pairs"), (1, "single policies")):
            alarms = R.false_alarms(pool, R.NORMALS, size)
            out["false_alarms"][f"{name}, {label}"] = dict(tried=len(alarms), with_a_finding=sum(bool(a[2]) for a in alarms), findings=[dict(subject=a[0], floor=round(a[1], 2), first=a[2][0]) for a in alarms if a[2]])
            print(f"   false alarms, normal {label} the floor has not seen: {sum(bool(a[2]) for a in alarms)} of {len(alarms)}" + "".join(f"\n      {a[0]}: {brief(a[2])}" for a in alarms if a[2]))
        base = pool.wins[B1.CONTROLS[0]] & pool.wins[B1.CONTROLS[1]]
        old = {c: B1.search(pool.x[base], pool.wins[c][base]) for c in R.NORMALS if c not in B1.CONTROLS}
        out["first_rule_false_alarms"][name] = dict(tried=len(old), with_a_finding=sum(bool(v) for v in old.values()), first={c: v[0] for c, v in old.items() if v})
        print(f"   the first test's rule on the eight other normal policies: {sum(bool(v) for v in old.values())} of {len(old)} get a finding"
              + "".join(f"\n      {c}: {v[0]['quantity']} {'<=' if v[0]['weaker_side'] == 'low' else '>'} {v[0]['threshold']} ({v[0]['at_or_below']['percent']}% / {v[0]['above']['percent']}%)" for c, v in old.items() if v))
    pairs_alarmed = collections.Counter(tuple(f["subject"]) for key, v in out["false_alarms"].items() if key.endswith("pairs") for f in v["findings"])
    out["false_alarms"]["pairs with a finding in any pool"] = dict(tried=45, with_a_finding=len(pairs_alarmed))
    print(f"\nfalse alarms in any pool: {len(pairs_alarmed)} of 45 normal pairs")
    for h in holes:
        entry, found_by_pool = dict(h, pools={}), {}
        for name, pool in pools.items():
            inside = region(pool, h)
            found = pool.findings(h["seeds"], R.NORMALS, floors[name][0])
            found_by_pool[name] = found
            alone = {p: pool.findings([p], R.NORMALS, floors[name][1]) for p in h["seeds"]}
            base = pool.wins[B1.CONTROLS[0]] & pool.wins[B1.CONTROLS[1]]
            first = {p: B1.search(pool.x[base], pool.wins[p][base]) for p in h["seeds"]}
            rate = lambda who, m: round(100 * float(pool.share(who)[m].mean()), 1) if m.any() else None  # noqa: E731
            entry["pools"][name] = dict(
                scenes_inside_the_planted_region=int(inside.sum()), planted_percent_inside=rate(h["seeds"], inside), normal_percent_inside=rate(R.NORMALS, inside),
                planted_percent_outside=rate(h["seeds"], ~inside), normal_percent_outside=rate(R.NORMALS, ~inside),
                findings=found, named=R.is_named(found, h), rank_of_planted=next((k + 1 for k, f in enumerate(found) if f["quantity"] == h["quantity"]), None),
                each_seed_alone={p: dict(named=R.is_named(v, h), first=v[0] if v else None) for p, v in alone.items()},
                first_rule={p: dict(named=bool(v and v[0]["quantity"] == h["quantity"] and v[0]["weaker_side"] == h["side"]), first=v[0] if v else None) for p, v in first.items()})
        entry["result"] = R.result_of(found_by_pool, h)
        out["holes"].append(entry)
        print(f"\n{h['name']} ({'first test' if h['first_test'] else 'new'}): left out of training: {h['quantity']} {'<=' if h['side'] == 'low' else '>='} {h['threshold']} ({h['left_out_percent']}% of scenes)  ->  {entry['result'].upper()}")
        for name, e in entry["pools"].items():
            seeds = ", ".join(f"seed {k} {'named' if v['named'] else ('other: ' + v['first']['quantity'] if v['first'] else 'nothing')}" for k, v in enumerate(e["each_seed_alone"].values()))
            old = ", ".join(f"seed {k} {'named' if v['named'] else ('other: ' + v['first']['quantity'] if v['first'] else 'nothing')}" for k, v in enumerate(e["first_rule"].values()))
            print(f"   {name:15} region holds {e['scenes_inside_the_planted_region']:4} scenes: planted {e['planted_percent_inside']}% against normal {e['normal_percent_inside']}% inside, {e['planted_percent_outside']}% against {e['normal_percent_outside']}% outside")
            print(f"   {'':15} {'NAMED' if e['named'] else 'not named'} (rank of planted {e['rank_of_planted']}): {brief(e['findings'])}")
            print(f"   {'':15} each seed alone: {seeds} | first test's rule: {old}")
    for label, group in (("new plantings (7 to 11)", [e for e in out["holes"] if not e["first_test"]]), ("first test's plantings (1 to 6)", [e for e in out["holes"] if e["first_test"]]), ("all eleven", out["holes"])):
        count = collections.Counter(e["result"] for e in group)
        out.setdefault("summary", {})[label] = dict(count)
        print(f"\n{label}: " + ", ".join(f"{count.get(k, 0)} {k}" for k in ("found and named", "flagged, not named", "missed")))
    (HERE / "floor_v5_score.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"check": check, "freeze": freeze, "draw": draw, "scenes": scenes, "names": names, "same": same, "score": score}[sys.argv[1]]()
