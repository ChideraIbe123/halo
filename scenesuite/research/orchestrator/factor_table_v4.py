"""Success by factor and level for the v4 suites: each level's scenes against the pool of all-default scenes, with
the scripted controller's solve rate beside the policies' (the scripted controller runs with the physics settings
only; errors in what a policy reads and knocks do not reach it).

    python3 orchestrator/factor_table_v4.py marker_in_mug spoon_on_plate

Reads results/plan_v4_<task>.json, suite_v4_<task>.jsonl and sim_v4_<task>.json; writes results/factor_table_v4_<task>.json.
The policies' rate is counted on every scene that settles, pooled over the policies; a level is marked when it differs
from the default pool by more than chance would explain (two-sided z above 2.58).
"""
import collections
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / "results"


def rate(rows, policies):
    settled = [r for r in rows if r.get("stage3")]
    wins = sum(bool(r["policy"].get(p)) for r in settled for p in policies)
    trials = len(settled) * len(policies)
    return dict(scenes=len(rows), settles=len(settled), scripted=sum(bool(r.get("scripted")) for r in settled), trials=trials, wins=wins,
                percent=round(100 * wins / trials, 1) if trials else None, scripted_percent=round(100 * sum(bool(r.get("scripted")) for r in settled) / len(settled), 1) if settled else None)


def z_score(a, b):
    if not a["trials"] or not b["trials"]:
        return 0.0
    p = (a["wins"] + b["wins"]) / (a["trials"] + b["trials"])
    spread = math.sqrt(p * (1 - p) * (1 / a["trials"] + 1 / b["trials"]))
    return (a["wins"] / a["trials"] - b["wins"] / b["trials"]) / spread if spread else 0.0


def table(task):
    plan = json.loads((HERE / f"plan_v4_{task}.json").read_text())["plan"]
    suite = [json.loads(line) for line in (HERE / f"suite_v4_{task}.jsonl").read_text().splitlines() if line.strip()]
    sim = {row["id"]: row for row in json.loads((HERE / f"sim_v4_{task}.json").read_text())}
    policies = sorted({name for row in sim.values() for name in row.get("policy", {})})
    rows_of = lambda cases: [sim[f"{task}-{c['case_id']}"] for c in cases if c["status"] == "built" and f"{task}-{c['case_id']}" in sim]  # noqa: E731
    default = rate(rows_of([c for c in suite if c["mode"] == "default"]), policies)
    result = dict(task=task, policies=policies, default_pool=default, combined=rate(rows_of([c for c in suite if c["mode"] == "combined"]), policies), factors={}, objects={})
    for factor in plan["factors"]:
        own = [c for c in suite if c["mode"] == "sweep" and c["varied"] == factor["name"]]
        levels = []
        for index, level in enumerate(factor["levels"]):
            if index == factor["default_level"]:
                levels.append(dict(label=level["label"], default=True))
                continue
            r = rate(rows_of([c for c in own if c["levels"][factor["name"]] == index]), policies)
            z = z_score(r, default)
            levels.append(dict(label=level["label"], default=False, **r, change_points=None if r["percent"] is None else round(r["percent"] - default["percent"], 1), z=round(z, 2), marked=abs(z) > 2.58))
        result["factors"][factor["name"]] = dict(family=factor.get("family"), levels=levels)
    by_object = collections.defaultdict(list)          # every object used in sweep cases of the object factor
    for c in suite:
        if c["mode"] == "sweep" and c.get("object_variant"):
            by_object[c["object"]].append(c)
    for name, cases in sorted(by_object.items()):
        r = rate(rows_of(cases), policies)
        sizes = [c["scene"] for c in cases]
        result["objects"][name] = dict(**r, height_cm=round(100 * sum(s["H"] for s in sizes) / len(sizes), 1), width_cm=round(100 * sum(s["W"] for s in sizes) / len(sizes), 1),
                                       length_cm=round(100 * sum(s["L"] for s in sizes) / len(sizes), 1))
    (HERE / f"factor_table_v4_{task}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def show(result):
    d, c = result["default_pool"], result["combined"]
    print(f"\n=== {result['task']} === policies {result['policies']}")
    print(f"default pool: {d['scenes']} scenes, {d['settles']} settle, scripted {d['scripted_percent']}%, policies {d['percent']}%")
    print(f"all factors at once: {c['scenes']} scenes, {c['settles']} settle, scripted {c['scripted_percent']}%, policies {c['percent']}%")
    print(f"{'family / factor / level':66} {'n':>3} {'settle':>6} {'script%':>7} {'policy%':>7} {'change':>7}")
    for name, factor in result["factors"].items():
        print(f"[{factor['family']}] {name}")
        for level in factor["levels"]:
            if level["default"]:
                continue
            note = ("  HARDER" if level["z"] < 0 else "  EASIER") if level["marked"] else ""
            pct = "    n/a" if level["percent"] is None else f"{level['percent']:7.1f}"
            sp = "    n/a" if level["scripted_percent"] is None else f"{level['scripted_percent']:7.1f}"
            chg = "    n/a" if level["change_points"] is None else f"{level['change_points']:+7.1f}"
            print(f"    {level['label'][:62]:62} {level['scenes']:3} {level['settles']:6} {sp} {pct} {chg}{note}")
    print("objects used in place of the original (object, size in cm as it rests: length x width x height):")
    for name, o in sorted(result["objects"].items(), key=lambda kv: kv[1]["percent"] if kv[1]["percent"] is not None else 999):
        print(f"    {name[:22]:22} {o['length_cm']:5.1f} x {o['width_cm']:4.1f} x {o['height_cm']:4.1f} | n {o['scenes']:3} | settle {o['settles']:3} | scripted {o['scripted_percent']}% | policies {o['percent']}%")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        show(table(task))
