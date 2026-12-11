"""Success by factor and level for the larger suite: each level's scenes against the pool of all-default scenes.

    python3 orchestrator/factor_table_big.py marker_in_mug spoon_on_plate

Reads results/plan_v3_<task>.json, suite_v3big_<task>.jsonl and sim_big_<task>.json; writes results/factor_table_big_<task>.json.
A policy's rate is counted on the scenes the scripted controller solved, pooled over the policies in the file. A level
is marked when its rate differs from the default pool's by more than chance would explain (two-sided z above 2.58,
about 1 in 100), which with a few dozen levels per task still leaves room for one false mark in every few tasks.
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"


def rate(rows, policies):
    solved = [r for r in rows if r.get("stage3") and r.get("scripted")]
    wins = sum(bool(r["policy"].get(p)) for r in solved for p in policies)
    return dict(scenes=len(rows), settles=sum(bool(r.get("stage3")) for r in rows), scripted_solves=len(solved), trials=len(solved) * len(policies), wins=wins,
                percent=round(100 * wins / (len(solved) * len(policies)), 1) if solved else None, by_policy={p: sum(bool(r["policy"].get(p)) for r in solved) for p in policies})


def z_score(a, b):
    if not a["trials"] or not b["trials"]:
        return 0.0
    p = (a["wins"] + b["wins"]) / (a["trials"] + b["trials"])
    spread = math.sqrt(p * (1 - p) * (1 / a["trials"] + 1 / b["trials"]))
    return (a["wins"] / a["trials"] - b["wins"] / b["trials"]) / spread if spread else 0.0


def table(task):
    plan = json.loads((HERE / f"plan_v3_{task}.json").read_text())["plan"]
    suite = [json.loads(line) for line in (HERE / f"suite_v3big_{task}.jsonl").read_text().splitlines() if line.strip()]
    sim = {row["id"]: row for row in json.loads((HERE / f"sim_big_{task}.json").read_text())}
    policies = sorted({name for row in sim.values() for name in row.get("policy", {})})
    rows_of = lambda cases: [sim[f"{task}-{c['case_id']}"] for c in cases if c["status"] == "built" and f"{task}-{c['case_id']}" in sim]  # noqa: E731
    default = rate(rows_of([c for c in suite if c["mode"] == "default"]), policies)
    result = dict(task=task, policies=policies, default_pool=default, factors={})
    for factor in plan["factors"]:
        own = [c for c in suite if c["mode"] == "sweep" and c["varied"] == factor["name"]]
        if not own:
            continue
        levels = []
        for index, level in enumerate(factor["levels"]):
            if index == factor["default_level"]:
                levels.append(dict(label=level["label"], default=True))
                continue
            cases = [c for c in own if c["levels"][factor["name"]] == index]
            r = rate(rows_of(cases), policies)
            z = z_score(r, default)
            levels.append(dict(label=level["label"], default=False, requested=len(cases), built=sum(c["status"] == "built" for c in cases), **r,
                               change_points=None if r["percent"] is None else round(r["percent"] - default["percent"], 1), z=round(z, 2), marked=abs(z) > 2.58))
        result["factors"][factor["name"]] = dict(family=factor.get("family"), measure=factor.get("measure"), sets=factor.get("sets"), levels=levels)
    (HERE / f"factor_table_big_{task}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def show(result):
    d = result["default_pool"]
    print(f"\n=== {result['task']} === policies {result['policies']}")
    print(f"default pool: {d['scenes']} scenes, {d['settles']} settle, scripted solves {d['scripted_solves']}, policies succeed {d['percent']}% ({d['by_policy']})")
    print(f"{'factor / level':54} {'built':>5} {'solved':>6} {'policy %':>8} {'change':>7}  note")
    for name, factor in result["factors"].items():
        print(f"{name} [{factor['family']}]")
        for level in factor["levels"]:
            if level["default"]:
                print(f"   {level['label'][:50]:50}  (default)              {d['percent']:5.1f}")
                continue
            note = ("HARDER" if level["z"] < 0 else "EASIER") if level["marked"] else ""
            note += "" if level["scripted_solves"] == level["scenes"] else f" scripted fails {level['scenes'] - level['scripted_solves']}"
            pct = "   n/a" if level["percent"] is None else f"{level['percent']:6.1f}"
            chg = "    n/a" if level["change_points"] is None else f"{level['change_points']:+7.1f}"
            print(f"   {level['label'][:50]:50} {level['built']:5} {level['scripted_solves']:6} {pct:>8} {chg}  {note}")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        show(table(task))
