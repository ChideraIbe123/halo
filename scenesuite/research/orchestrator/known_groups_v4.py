"""Do the v4 suites order policies the way the team's neutral tests do, and does each policy get its own profile?

    python3 orchestrator/known_groups_v4.py

Reads results/sim_v4_<task>.json (the two better policies), sim_v4_weak_<task>.json (the five earlier policies), the
suites and plans, and the neutral-test rows (sim_neutral.json for the five, sim_neutral2_better.json for the two);
writes results/known_groups_v4.json.
"""
import json
from pathlib import Path

from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent / "results"
TASKS = ("marker_in_mug", "spoon_on_plate")


def pct(values):
    values = list(values)
    return round(100 * sum(values) / len(values), 1) if values else None


def neutral_scores():
    out = {}
    for name in ("sim_neutral.json", "sim_neutral2_better.json"):
        rows = json.loads((HERE / name).read_text())
        for policy in sorted({p for r in rows for p in r.get("policy", {})}):
            out[policy] = dict(test=name, percent=pct(bool(r.get("policy", {}).get(policy)) for r in rows))
    return out


def suite_scores(task):
    plan = json.loads((HERE / f"plan_v4_{task}.json").read_text())["plan"]
    suite = [json.loads(line) for line in (HERE / f"suite_v4_{task}.jsonl").read_text().splitlines() if line.strip()]
    rows = {}
    for name in (f"sim_v4_{task}.json", f"sim_v4_weak_{task}.json"):
        for r in json.loads((HERE / name).read_text()):
            rows.setdefault(r["id"], dict(stage3=r.get("stage3"), policy={}))["policy"].update(r.get("policy", {}))
    cases = [dict(c, row=rows[f"{task}-{c['case_id']}"]) for c in suite if rows.get(f"{task}-{c['case_id']}", {}).get("stage3")]
    policies = sorted({p for c in cases for p in c["row"]["policy"]})
    family = {f["name"]: f["family"] for f in plan["factors"]}
    out = {}
    for p in policies:
        won = lambda group: pct(bool(c["row"]["policy"].get(p)) for c in group)  # noqa: E731
        cells = {}
        for f in plan["factors"]:
            for i, level in enumerate(f["levels"]):
                if i != f["default_level"]:
                    cells[f"{f['name']}: {level['label']}"] = won([c for c in cases if c["mode"] == "sweep" and c["varied"] == f["name"] and c["levels"][f["name"]] == i])
        out[p] = dict(default=won([c for c in cases if c["mode"] == "default"]), one_factor=won([c for c in cases if c["mode"] == "sweep"]),
                      all_at_once=won([c for c in cases if c["mode"] == "combined"]), whole_suite=won(cases),
                      by_family={fam: won([c for c in cases if c["mode"] == "sweep" and family[c["varied"]] == fam]) for fam in dict.fromkeys(family.values())}, cells=cells)
    return out


if __name__ == "__main__":
    neutral = neutral_scores()
    suites = {task: suite_scores(task) for task in TASKS}
    policies = sorted(neutral, key=lambda p: -neutral[p]["percent"])
    print(f"{'policy':14} {'neutral':>8} | " + " | ".join(f"{t[:14]:14} default  one-f   all" for t in TASKS))
    for p in policies:
        print(f"{p:14} {neutral[p]['percent']:8.1f} | " + " | ".join(f"{'':14} {suites[t][p]['default']:7.1f} {suites[t][p]['one_factor']:6.1f} {suites[t][p]['all_at_once']:5.1f}" for t in TASKS))
    whole = {p: sum(suites[t][p]["whole_suite"] for t in TASKS) / len(TASKS) for p in policies}
    earlier = [p for p in policies if neutral[p]["test"] == "sim_neutral.json"]
    rho_all = spearmanr([neutral[p]["percent"] for p in policies], [whole[p] for p in policies])
    rho_earlier = spearmanr([neutral[p]["percent"] for p in earlier], [whole[p] for p in earlier])
    print(f"rank agreement, all {len(policies)} policies: {rho_all.correlation:.2f}; the {len(earlier)} earlier policies alone (same neutral test): {rho_earlier.correlation:.2f}")
    print("by family, one-factor cases:")
    for t in TASKS:
        fams = list(suites[t][policies[0]]["by_family"])
        print(f"  {t}: " + "  ".join(f[:16] for f in fams))
        for p in policies:
            print(f"    {p:14} " + "  ".join(f"{suites[t][p]['by_family'][f]:16.1f}" for f in fams))
    (HERE / "known_groups_v4.json").write_text(json.dumps(dict(neutral=neutral, suites=suites, whole_suite_mean=whole, rank_agreement_all=round(float(rho_all.correlation), 3),
                                                                rank_agreement_earlier=round(float(rho_earlier.correlation), 3)), indent=1) + "\n")
