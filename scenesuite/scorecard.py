"""The framework's own scorecard: one line per example run, and how every standard condition came out across them.

It reads the reports and replicate results already written under runs/; it runs nothing.
"""

from scenesuite import runs
from scenesuite.settings import STANDARD

SHORT = {
    "policy weakness": "WEAK",
    "slow, not wrong": "slow",
    "mixed": "mixed",
    "shared limit": "limit",
    "no reference": "no-ref",
}
OBJECTS = "other objects"


def collect(tag):
    """Every report of a tag, in run order."""
    out = []
    for path in sorted(runs.RUNS.glob(f"*/report_{tag}_*.json")):
        made = runs.read_json(path.parent / runs.BUILD)
        out.append(
            dict(
                name=path.stem.removeprefix(f"report_{tag}_"),
                report=runs.read_json(path),
                plan=runs.read_json(runs.run_dir(made["plan_run"]) / runs.PLAN),
                build=made,
            )
        )
    return out


def _first(report, sets=None, variant=False):
    """The first affected level of a standard condition (or of the object factor) as a short string."""
    for f in report["findings"]:
        if (variant and f["sets"] == "object_variant") or (sets and f["sets"] == sets):
            return f"{SHORT[f['verdict']]} {f['from_level'].split(' (')[0]}"[:22]
    return "."


def lines(entries):
    """The scorecard as text lines."""
    out = [
        "EXAMPLES",
        f"{'run':24} {'policies':10} {'scenes':>6} {'cells':>5} {'short':>5} {'check':>5} {'plan calls':>10} {'plan $':>6} {'run $':>6} {'base %':>6} "
        f"{'affected factors (standard, planner)':>36} {'regions':>7}  two draws: verdicts agree, regions confirmed",
    ]
    for e in entries:
        r, s, rep = e["report"], e["report"]["suite"], e["report"]["replicate"]
        again = (
            f"{rep['agreement']['same_affected_or_not_percent']}% (kappa {rep['agreement']['kappa']}), {rep['regions']['confirmed']} of {rep['regions']['regions']}"
            if rep
            else "one draw only"
        )
        dollars = sum(m.get("estimated_dollars") or 0 for m in r["runs"])
        out.append(
            f"{r['key'][:24]:24} {e['name'][:10]:10} {s['scenes_in_every_draw']:6} {s['cells']:5} {len(s['cells_short']):5} {e['build']['independent_check_problems']:5} "
            f"{len(e['plan']['attempts']):10} {e['plan']['dollars']:6.2f} {dollars:6.2f} {r['nothing_changed']['policy_percent']:6.1f} "
            f"{len(r['findings']):17} ({r['findings_by_source']['standard']:2}, {r['findings_by_source']['planner']:2})        {len(r['weak_regions']['one_quantity']):7}  {again}"
        )
    both = [e["report"]["replicate"] for e in entries if e["report"]["replicate"]]
    if both:
        cells, same = (
            sum(b["agreement"]["cells"] for b in both),
            sum(b["agreement"]["affected_in_both"] + b["agreement"]["affected_in_neither"] for b in both),
        )
        found, held = sum(b["regions"]["regions"] for b in both), sum(b["regions"]["confirmed"] for b in both)
        out += [
            "",
            f"Over the {len(both)} reports with two draws: the draws agree on affected or not in {same} of {cells} cells ({100 * same / cells:.1f}%), "
            f"and {held} of {found} weak regions found on the first draw are confirmed on the second's fresh scenes.",
        ]
    out += [
        "",
        "EVERY STANDARD CONDITION ACROSS THE EXAMPLES (first level with an effect; WEAK = the policy's own weakness, limit = a careful controller fails too)",
    ]
    width = 23
    out.append(f"{'':20}" + "".join(f"{(e['report']['key'][:12] + ':' + e['name'][:8]):{width}}" for e in entries))
    for setting, (name, *_rest) in STANDARD.items():
        out.append(f"{name:20}" + "".join(f"{_first(e['report'], sets=setting):{width}}" for e in entries))
    out.append(f"{OBJECTS:20}" + "".join(f"{_first(e['report'], variant=True):{width}}" for e in entries))
    out += ["", "WHAT THE PLANNER'S OWN FACTORS FOUND (beyond the standard conditions and the object groups)"]
    for e in entries:
        own = [f for f in e["report"]["findings"] if f["source"] == "planner" and f["sets"] != "object_variant"]
        out.append(
            f"  {e['report']['key'][:24]:24} {e['name'][:10]:10} "
            + ("; ".join(f'{f["factor"]} ({SHORT[f["verdict"]]} from "{f["from_level"]}")' for f in own) or "nothing")
        )
    return out


def make(tag):
    entries = collect(tag)
    text = "\n".join(lines(entries)) + "\n"
    (runs.RUNS / f"scorecard_{tag}.txt").write_text(text, encoding="utf-8")
    return text
