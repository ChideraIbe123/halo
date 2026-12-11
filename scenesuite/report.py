"""A run's report: what the suite holds, how the policy did with nothing changed, which conditions break it and
whether a careful controller breaks there too, and the weak regions nobody named.

The suite is rebuilt from the saved plan (same seed, same scenes), so a report needs only the plan and the outcomes.
"""

import hashlib
import json

import numpy as np

from scenesuite import build, regions, replicate, runs, verdict
from scenesuite.features import FEATURES

GROUPS = (
    ("policy weakness", "BREAKS THE POLICY, AND A CAREFUL CONTROLLER COPES"),
    ("slow, not wrong", "SLOW, NOT WRONG (succeeds with three times the time limit)"),
    ("mixed", "PARTLY THE POLICY, PARTLY A LIMIT ANY CONTROLLER SHARES"),
    ("shared limit", "A LIMIT ANY CAREFUL CONTROLLER SHARES"),
    ("no reference", "DROPS, BUT THE REFERENCE CONTROLLER IS UNKNOWN THERE"),
)
POOL = "pool"  # the task key of several draws read as one suite
NOTES = (
    "A number here describes these policy weights. Two policies trained the same way with different seeds differed by a median of 12 points "
    "in mid-range cells of 40 scenes, so a claim about a training recipe needs several seeds.",
    "A verdict compares each cell with the pool where nothing changed and with a reference controller under the same condition; a cell counts as "
    "affected only when the drop is more than 5 points and more than chance at 0.001.",
    'Simulator only. The policy reads 24 numbers, not images, so "sees badly" means errors added to those numbers. Every object is a box.',
)


def suite_hash(records):
    """A fingerprint of a built suite: the same plan, seed and code give the same one."""
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def rebuilt(key):
    """(saved plan, build record, suite plan, case records) of a run, the suite rebuilt as it was built."""
    made = runs.read_json(runs.run_dir(key) / runs.BUILD)
    saved = runs.read_json(runs.run_dir(made["plan_run"]) / runs.PLAN)
    suite_plan, records, _ = build.build_suite(saved, made["task_key"], seed=made["seed"], size=made["size"])
    if suite_hash(records) != made["suite_sha256"]:
        raise RuntimeError(
            f"{key}: the rebuilt suite differs from the one recorded in {runs.BUILD}; rebuild it and rerun the scenes"
        )
    return saved, made, suite_plan, records


def coverage(cases):
    """The span of every scene quantity over the undisturbed scenes: lowest, 5th and 95th percentile, highest."""
    out = {}
    for name, fn in FEATURES.items():
        values = np.array([fn(c["scene"]) for c in cases])
        out[name] = [
            round(float(v), 1)
            for v in (values.min(), np.percentile(values, 5), np.percentile(values, 95), values.max())
        ]
    return out


def findings(table, draws=()):
    """Every affected cell, grouped by factor: the levels in the order tested with their verdicts. `draws` are the
    verdict tables of the single draws pooled in `table`; a level then says what each draw found on its own."""
    alone = [{(f["name"], k): lv["verdict"] for f in d["factors"] for k, lv in enumerate(f["levels"])} for d in draws]
    out = []
    for f in table["factors"]:
        hit = [
            dict(lv, position=k) for k, lv in enumerate(f["levels"]) if lv["verdict"] not in ("no effect", "no scenes")
        ]
        if hit:
            first = hit[0]
            out.append(
                dict(
                    factor=f["name"],
                    source=f["source"],
                    family=f["family"],
                    sets=f["sets"],
                    verdict=first["verdict"],
                    from_level=first["label"],
                    levels=[
                        dict(
                            level=lv["label"],
                            verdict=lv["verdict"],
                            scenes=lv["scenes"],
                            policy_percent=lv["policy_percent"],
                            policy_interval=lv["policy_interval"],
                            with_more_time_percent=lv["with_more_time_percent"],
                            reference_percent=lv["reference_percent"],
                            shared_percent=lv.get("shared_percent"),
                            draws=[d[(f["name"], lv["position"])] for d in alone],
                        )
                        for lv in hit
                    ],
                )
            )
    return out


def pooled(draws):
    """Several draws of one plan as one suite: (case records, outcome rows) with each draw's ids kept apart.
    `draws` holds (task key, case records, outcome rows) per draw."""
    records, rows = [], []
    for n, (task_key, cases, outcomes) in enumerate(draws):
        records += [dict(c, case_id=f"{n}:{c['case_id']}") for c in cases]
        rows += [dict(r, id=f"{POOL}-{n}:{r['id'].removeprefix(task_key + '-')}") for r in outcomes]
    return records, rows


def make(key, tag="main", policies=None, second=None):
    """The report of one run for the named policies (all that ran when None), their runs pooled in every cell.

    With `second`, a run built from the same plan with another seed, every cell pools both draws, each finding says
    what the draws found on their own, and the weak regions found on the first draw are tested on the second's
    fresh scenes."""
    saved, made, suite_plan, records = rebuilt(key)
    outcomes = runs.read_json(runs.run_dir(key) / f"outcomes_{tag}.json.gz")
    task_key = made["task_key"]
    table = verdict.table(task_key, suite_plan, records, outcomes["rows"], policies)
    cases, rows = regions.undisturbed(task_key, suite_plan, records, outcomes["rows"])
    found = regions.search(task_key, suite_plan, records, outcomes["rows"], policies)
    built, metas, alone, again = made["summary"]["built"], [outcomes["meta"]], (), None
    if second:
        _, made2, _, records2 = rebuilt(second)
        if made2["plan_run"] != made["plan_run"] or made2["suite_sha256"] == made["suite_sha256"]:
            raise ValueError(f"{second} is not another draw of the plan of {key}")
        outcomes2 = runs.read_json(runs.run_dir(second) / f"outcomes_{tag}.json.gz")
        alone = (table, verdict.table(made2["task_key"], suite_plan, records2, outcomes2["rows"], policies))
        fresh = regions.undisturbed(made2["task_key"], suite_plan, records2, outcomes2["rows"])
        again = dict(agreement=replicate.agreement(*alone), regions=replicate.confirm(found, *fresh, policies))
        table = verdict.table(
            POOL,
            suite_plan,
            *pooled([(task_key, records, outcomes["rows"]), (made2["task_key"], records2, outcomes2["rows"])]),
            policies,
        )
        built, metas = built + made2["summary"]["built"], metas + [outcomes2["meta"]]
    planner = [f for f in suite_plan["factors"] if f["source"] == "planner"]
    affected = findings(table, alone)
    return dict(
        key=key,
        draws=[key] + ([second] if second else []),
        task=saved["task"],
        tag=tag,
        policies=table["policies"],
        planner=saved.get(
            "planner", dict(model="gpt-6.2-astra", effort="xhigh", prompt="format 4, with findings about two policies")
        ),
        suite=dict(
            made["summary"],
            scenes_in_every_draw=built,
            seed=made["seed"],
            suite_sha256=made["suite_sha256"],
            planner_factors=[f["name"] for f in planner],
            not_applicable=suite_plan.get("not_applicable", []),
            undisturbed_scenes_the_scripted_controller_solves=len(cases),
        ),
        runs=metas,
        nothing_changed=table["default"],
        findings=affected,
        findings_by_source={s: sum(f["source"] == s for f in affected) for s in ("standard", "planner")},
        no_effect=[
            f["name"]
            for f in table["factors"]
            if all(lv["verdict"] in ("no effect", "no scenes") for lv in f["levels"])
        ],
        pairs=table["pairs"],
        weak_regions=found,
        replicate=again,
        coverage=coverage(cases),
        table=table,
        notes=list(NOTES),
    )


def findings_text(report):
    """What a report found, as the few plain lines a planner is given for a follow-up plan."""
    out = []
    for f in report["findings"]:
        worst = min(f["levels"], key=lambda lv: lv["policy_percent"])
        whose = {
            "policy weakness": "the policy's own weakness (a careful controller copes)",
            "slow, not wrong": "the policy succeeds when given three times the time limit",
            "mixed": "partly the policy, partly a limit a careful controller shares",
            "shared limit": "a careful controller fails as well",
            "no reference": "the careful controller could not be run there",
        }[f["verdict"]]
        out.append(
            f"- {f['factor']}"
            + (f" (sets {f['sets']})" if isinstance(f["sets"], str) else "")
            + f': success drops from level "{f["from_level"]}", '
            f'down to {worst["policy_percent"]}% at "{worst["level"]}"; {whose}.'
        )
    tested = report["replicate"]["regions"]["tested"] if report["replicate"] else []
    for t in tested:
        if t["confirmed"]:
            side = "at or below" if t["weaker_side"] == "at or below" else "above"
            out.append(
                f"- weak region nobody named, confirmed on fresh scenes: {t['quantity']} {side} {t['threshold']}: {t['fresh']['weaker_side']['percent']}% "
                f"against {t['fresh']['other_side']['percent']}% elsewhere."
            )
    out.append("- no effect over the whole range tested: " + (", ".join(report["no_effect"]) or "nothing") + ".")
    return "\n".join(out) + "\n"


def text(report):
    """The report as plain text."""
    s, d, task, again = report["suite"], report["nothing_changed"], report["task"], report["replicate"]
    kinds = s["built_by_kind"]
    out = [
        f"TASK      {task['text']}   [{report['key']}]",
        f"POLICIES  {', '.join(report['policies'])}" + ("  (runs pooled)" if len(report["policies"]) > 1 else ""),
        "",
        "THE SUITE",
        f"  {s['built']} scenes built from {s['cases']} cases: {kinds.get('default', 0)} with nothing changed, {kinds.get('sweep', 0)} with one thing changed "
        f"({s['cells']} cells), {kinds.get('pair', 0)} with two things changed.",
        f"  {s['factors']} factors: {s['standard_factors']} standard conditions and {len(s['planner_factors'])} written for this task by the planner "
        f"({report['planner']['model']}): {', '.join(s['planner_factors'])}.",
        f"  {s['objects_used']} different objects; the random pool holds {s['random_pool']['scenes']} scenes over {s['random_pool']['objects']} objects.",
        "  Cells short of scenes: "
        + (
            "; ".join(f"{c['factor']} / {c['level']} ({c['built']} of {c['wanted']})" for c in s["cells_short"])
            or "none"
        )
        + ".",
    ]
    if again:
        a = again["agreement"]
        out += [
            f"  A second draw of the same plan with fresh scenes ({report['draws'][1]}) is pooled into every cell below: {s['scenes_in_every_draw']} scenes in all.",
            f"  On their own the two draws agree on affected or not in {a['same_affected_or_not_percent']}% of the {a['cells']} cells; "
            f'a cell where they disagree is marked "draws differ".',
        ]
    out += [
        "",
        "WITH NOTHING CHANGED",
        f"  policies {d['policy_percent']}% of {d['trials']} runs (95% interval {d['policy_interval'][0]} to {d['policy_interval'][1]}); "
        f"scripted controller {d['scripted_percent']}% of {d['scenes']} scenes.",
    ]
    for wanted, title in GROUPS:
        group = [f for f in report["findings"] if f["verdict"] == wanted]
        if not group:
            continue
        out += ["", title]
        for f in group:
            out.append(f'  {f["factor"]} [{f["source"]}], from "{f["from_level"]}":')
            for lv in f["levels"]:
                ref = "unknown" if lv["reference_percent"] is None else f"{lv['reference_percent']}%"
                unsettled = len(lv["draws"]) == 2 and (lv["draws"][0] in replicate.AFFECTED) != (
                    lv["draws"][1] in replicate.AFFECTED
                )
                out.append(
                    f"      {lv['level'][:44]:44} policies {lv['policy_percent']:5.1f}% ({lv['policy_interval'][0]} to {lv['policy_interval'][1]}), with more time "
                    f"{lv['with_more_time_percent']}%, reference {ref}  ->  {lv['verdict']}"
                    + (f"   [draws differ: {lv['draws'][0]} / {lv['draws'][1]}]" if unsettled else "")
                )
    out += ["", "NO EFFECT OVER THE WHOLE RANGE TESTED", "  " + (", ".join(report["no_effect"]) or "none")]
    if again:
        out += [
            "",
            "WEAK REGIONS NOBODY NAMED (found on the first draw, then tested on the second draw's fresh scenes)",
        ]
        out += ["  " + line.strip() for line in replicate.region_lines(again["regions"])]
    else:
        out += ["", "WEAK REGIONS NOBODY NAMED (found and measured on the same scenes, so the rates overstate them)"]
        out += ["  " + line for line in regions.lines(report["weak_regions"])[1:]]
    out += ["", "EVERY CELL"] + verdict.lines(report["table"])[1:]
    out += ["", "WHAT THE UNDISTURBED SCENES SPAN (lowest, 5th percentile, 95th percentile, highest)"]
    out += [
        f"  {name:44} {lo:7.1f} {p5:7.1f} {p95:7.1f} {hi:7.1f}"
        for name, (lo, p5, p95, hi) in report["coverage"].items()
    ]
    out += ["", "HOW TO READ THIS"] + [f"  - {note}" for note in report["notes"]]
    return "\n".join(out) + "\n"
