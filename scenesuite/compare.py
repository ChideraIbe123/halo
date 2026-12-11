"""Two policies (or two groups of them) on the same scenes: where one does better than the other by more than the
luck of which scenes each happened to solve.

Per scene the score of a group is the share of its policies that solve it. A cell's difference is tested on the scenes
where the two scores differ (exact sign test), so scenes both solve or both fail say nothing either way.
"""

from scipy.stats import binomtest

ALPHA = 0.01
MIN_POINTS = 5.0


def _score(row, policies):
    return sum(bool(row["policy"].get(p)) for p in policies) / len(policies)


def cell(rows, a, b):
    """One group of scene rows: each side's success, the difference and whether it is more than chance."""
    rows = [r for r in rows if r.get("stage3")]
    if not rows:
        return dict(
            scenes=0, a_percent=None, b_percent=None, difference=None, a_ahead=0, b_ahead=0, verdict="no scenes"
        )
    sa, sb = [_score(r, a) for r in rows], [_score(r, b) for r in rows]
    a_ahead, b_ahead = sum(x > y for x, y in zip(sa, sb, strict=True)), sum(y > x for x, y in zip(sa, sb, strict=True))
    pa, pb = 100 * sum(sa) / len(rows), 100 * sum(sb) / len(rows)
    differs = (
        a_ahead + b_ahead > 0
        and binomtest(min(a_ahead, b_ahead), a_ahead + b_ahead, 0.5).pvalue < ALPHA
        and abs(pa - pb) > MIN_POINTS
    )
    verdict = "no difference" if not differs else ("first ahead" if pa > pb else "second ahead")
    return dict(
        scenes=len(rows),
        a_percent=round(pa, 1),
        b_percent=round(pb, 1),
        difference=round(pa - pb, 1),
        a_ahead=a_ahead,
        b_ahead=b_ahead,
        verdict=verdict,
    )


def table(key, suite_plan, records, outcomes, a, b):
    """Every cell of a suite for two groups of policies named `a` and `b`."""
    sim = {r["id"]: r for r in outcomes}
    rows = lambda cases: [
        sim[f"{key}-{c['case_id']}"] for c in cases if c["status"] == "built" and f"{key}-{c['case_id']}" in sim
    ]  # noqa: E731
    result = dict(
        task=key,
        first=list(a),
        second=list(b),
        nothing_changed=cell(rows([c for c in records if c["mode"] == "default"]), a, b),
        cells=[],
    )
    for f in suite_plan["factors"]:
        for i, level in enumerate(f["levels"]):
            if i == f["default_level"]:
                continue
            own = [
                c for c in records if c["mode"] == "sweep" and c["varied"] == f["name"] and c["levels"][f["name"]] == i
            ]
            result["cells"].append(
                dict(factor=f["name"], source=f["source"], level=level["label"], **cell(rows(own), a, b))
            )
    result["pairs"] = cell(rows([c for c in records if c["mode"] == "pair"]), a, b)
    result["every_scene"] = cell(list(sim.values()), a, b)
    return result


def gaps(result):
    """How far apart the two sides are over the cells: all of them, and those where success is neither near 0 nor
    near 100 (between 10% and 90% on average), where a difference has room to show."""

    def summary(cells):
        values = sorted(abs(c["difference"]) for c in cells)
        if not values:
            return None
        at = lambda share: values[min(len(values) - 1, round(share * (len(values) - 1)))]  # noqa: E731
        return dict(
            cells=len(values),
            median=at(0.5),
            percentile_90=at(0.9),
            largest=values[-1],
            beyond_chance=sum(c["verdict"] != "no difference" for c in cells),
        )

    cells = [c for c in result["cells"] if c["scenes"]]
    return dict(
        every_cell=summary(cells),
        mid_range_cells=summary([c for c in cells if 10 < (c["a_percent"] + c["b_percent"]) / 2 < 90]),
    )


def lines(result):
    """The comparison as text lines: the totals, then every cell where the two differ."""
    first, second = ", ".join(result["first"]), ", ".join(result["second"])
    show = lambda c: (
        f"{c['a_percent']:5.1f}% against {c['b_percent']:5.1f}%  (ahead in {c['a_ahead']} and {c['b_ahead']} of {c['scenes']} scenes)"
    )  # noqa: E731
    out = [
        f"FIRST   {first}",
        f"SECOND  {second}",
        "",
        f"nothing changed          {show(result['nothing_changed'])}",
        f"two things changed       {show(result['pairs'])}",
        f"every scene of the suite {show(result['every_scene'])}",
        "",
    ]
    for verdict, title in (
        ("first ahead", f"CELLS WHERE {first} DOES BETTER"),
        ("second ahead", f"CELLS WHERE {second} DOES BETTER"),
    ):
        hit = sorted((c for c in result["cells"] if c["verdict"] == verdict), key=lambda c: -abs(c["difference"]))
        out += (
            [title]
            + [f"  {(c['factor'] + ' / ' + c['level'])[:58]:58} {show(c)}" for c in hit]
            + (["  none"] if not hit else [])
            + [""]
        )
    for name, g in gaps(result).items():
        if g:
            out.append(
                f"{name.replace('_', ' ')}: {g['cells']} cells, apart by {g['median']} points at the median, {g['percentile_90']} at the 90th percentile, {g['largest']} at most."
            )
    same = sum(c["verdict"] == "no difference" for c in result["cells"])
    out.append(f"No difference beyond chance in {same} of {len(result['cells'])} cells.")
    return out
