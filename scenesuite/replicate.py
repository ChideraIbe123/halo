"""Two independent draws of one plan's suite: do the verdicts agree, and do the weak regions found on the first hold
on the second's fresh scenes?

A weak region was chosen by a search over many quantities and thresholds, so the scenes it was found on overstate
it. The second draw never took part in that search: the region's two sides are compared there with one test each,
corrected for the number of regions tested.
"""

import numpy as np
from scipy.stats import fisher_exact

from scenesuite import regions
from scenesuite.features import FEATURES

ALPHA = 0.01
AFFECTED = ("policy weakness", "slow, not wrong", "mixed", "shared limit", "no reference")


def agreement(first, second):
    """Cell by cell, the verdicts of two verdict tables of the same plan, and how far the success rates are apart."""
    cells = []
    for fa, fb in zip(first["factors"], second["factors"], strict=True):
        for la, lb in zip(fa["levels"], fb["levels"], strict=True):
            if la["policy_percent"] is None or lb["policy_percent"] is None:
                continue
            cells.append(
                dict(
                    factor=fa["name"],
                    source=fa["source"],
                    level=la["label"],
                    first=la["verdict"],
                    second=lb["verdict"],
                    first_percent=la["policy_percent"],
                    second_percent=lb["policy_percent"],
                    scenes=[la["scenes"], lb["scenes"]],
                )
            )
    hit_a, hit_b = (
        np.array([c["first"] in AFFECTED for c in cells]),
        np.array([c["second"] in AFFECTED for c in cells]),
    )
    gaps = np.array([abs(c["first_percent"] - c["second_percent"]) for c in cells])
    either = hit_a | hit_b
    expected = hit_a.mean() * hit_b.mean() + (1 - hit_a.mean()) * (1 - hit_b.mean())
    observed = float((hit_a == hit_b).mean())
    return dict(
        cells=len(cells),
        affected_in_both=int((hit_a & hit_b).sum()),
        affected_in_first_only=int((hit_a & ~hit_b).sum()),
        affected_in_second_only=int((~hit_a & hit_b).sum()),
        affected_in_neither=int((~hit_a & ~hit_b).sum()),
        same_affected_or_not_percent=round(100 * observed, 1),
        kappa=round((observed - expected) / (1 - expected), 3) if expected < 1 else None,
        same_verdict_among_affected=f"{sum(c['first'] == c['second'] for c, e in zip(cells, either, strict=True) if e)} of {int(either.sum())}",
        rate_gap_points=dict(
            median=round(float(np.median(gaps)), 1),
            percentile_90=round(float(np.percentile(gaps, 90)), 1),
            largest=round(float(gaps.max()), 1),
        ),
        disagreements=[c for c, a, b in zip(cells, hit_a, hit_b, strict=True) if a != b],
    )


def confirm(found, cases, rows, policies=None):
    """Each one-quantity region of a first draw's search, tested on a second draw's undisturbed scenes."""
    x, y, _ = regions.runs_of(cases, rows, policies)
    names, tested = list(FEATURES), []
    for region in found["one_quantity"]:
        low = x[:, names.index(region["quantity"])] <= region["threshold"]
        weak_low = region["at_or_below"]["percent"] < region["above"]["percent"]
        weak, rest = (low, ~low) if weak_low else (~low, low)
        if weak.sum() == 0 or rest.sum() == 0:
            tested.append(dict(region, weaker_side="at or below" if weak_low else "above", fresh=None, confirmed=None))
            continue
        counts = [[int(y[weak].sum()), int((~y[weak]).sum())], [int(y[rest].sum()), int((~y[rest]).sum())]]
        p = float(fisher_exact(counts, alternative="less")[1])
        fresh = dict(
            weaker_side=dict(n=int(weak.sum()), percent=round(100 * float(y[weak].mean()), 1)),
            other_side=dict(n=int(rest.sum()), percent=round(100 * float(y[rest].mean()), 1)),
        )
        tested.append(
            dict(
                region,
                weaker_side="at or below" if weak_low else "above",
                fresh=fresh,
                p=p,
                confirmed=bool(p * len(found["one_quantity"]) < ALPHA),
            )
        )
    return dict(regions=len(tested), confirmed=sum(bool(t["confirmed"]) for t in tested), tested=tested)


def region_lines(tested):
    """The regions of a first draw with what the second draw's fresh scenes show, as text lines."""
    out = [f"{tested['confirmed']} of {tested['regions']} confirmed."]
    for t in tested["tested"]:
        side = "<=" if t["weaker_side"] == "at or below" else "> "
        was = t["at_or_below"] if t["weaker_side"] == "at or below" else t["above"]
        if t["fresh"] is None:
            out.append(f"    {t['quantity']:42} {side} {t['threshold']:6.1f}: no fresh scenes on one side")
            continue
        f = t["fresh"]
        out.append(
            f"    {t['quantity']:42} {side} {t['threshold']:6.1f}: found at {was['percent']:5.1f}% (n {was['n']}); fresh scenes {f['weaker_side']['percent']:5.1f}% "
            f"(n {f['weaker_side']['n']}) against {f['other_side']['percent']:5.1f}% elsewhere  ->  {'confirmed' if t['confirmed'] else 'not confirmed'}"
        )
    return out
