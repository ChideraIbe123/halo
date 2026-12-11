"""Two policies on the same scenes, and two draws of one plan, on cases whose answer is known."""

import numpy as np

from scenesuite import compare, replicate
from scenesuite.features import FEATURES

NAMES = list(FEATURES)


def rows(first_wins, second_wins, n):
    """n settled scenes; `first_wins` and `second_wins` are the sets of scene numbers each policy solves."""
    return [dict(stage3=True, policy=dict(a=k in first_wins, b=k in second_wins)) for k in range(n)]


def test_a_policy_ahead_on_the_scenes_where_they_differ():
    got = compare.cell(rows(set(range(40)), set(range(20)), 40), ["a"], ["b"])
    assert (got["a_percent"], got["b_percent"], got["a_ahead"], got["b_ahead"], got["verdict"]) == (
        100.0,
        50.0,
        20,
        0,
        "first ahead",
    )


def test_equal_rates_on_different_scenes_are_no_difference():
    got = compare.cell(rows(set(range(0, 30)), set(range(10, 40)), 40), ["a"], ["b"])
    assert (
        got["a_percent"] == got["b_percent"] == 75.0
        and (got["a_ahead"], got["b_ahead"]) == (10, 10)
        and got["verdict"] == "no difference"
    )


def test_a_few_scenes_apart_is_within_chance():
    got = compare.cell(rows(set(range(40)), set(range(37)), 40), ["a"], ["b"])
    assert got["difference"] == 7.5 and got["verdict"] == "no difference"


def test_scenes_that_do_not_settle_are_left_out():
    got = compare.cell(rows(set(range(40)), set(range(20)), 40) + [dict(stage3=False, policy={})] * 5, ["a"], ["b"])
    assert got["scenes"] == 40


def table(verdicts, rates):
    return dict(
        factors=[
            dict(
                name="f",
                source="standard",
                levels=[
                    dict(label=str(k), verdict=v, policy_percent=r, scenes=40)
                    for k, (v, r) in enumerate(zip(verdicts, rates, strict=True))
                ],
            )
        ]
    )


def test_agreement_counts_cells_and_names_the_disagreements():
    first = table(["no effect", "policy weakness", "shared limit", "no effect"], [100.0, 50.0, 30.0, 97.5])
    second = table(["no effect", "policy weakness", "mixed", "policy weakness"], [97.5, 55.0, 40.0, 80.0])
    got = replicate.agreement(first, second)
    assert (
        got["affected_in_both"],
        got["affected_in_neither"],
        got["affected_in_first_only"],
        got["affected_in_second_only"],
    ) == (2, 1, 0, 1)
    assert got["same_affected_or_not_percent"] == 75.0 and got["same_verdict_among_affected"] == "1 of 3"
    assert [d["level"] for d in got["disagreements"]] == ["3"] and got["rate_gap_points"]["largest"] == 17.5


def fresh(seed, weak_below=None, scenes=800):
    """Undisturbed cases and rows of one policy that solves 95% of scenes, and 40% where quantity 0 is at most `weak_below`."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.0, 0.3, scenes)
    cases = [
        dict(
            scene=dict(
                ox=0.5,
                oy=0.0,
                tx=0.5,
                ty=0.2,
                L=0.1,
                W=0.03,
                H=float(v),
                yaw_deg=0.0,
                target_half=0.1,
                target_height=0.02,
            )
        )
        for v in values
    ]
    chance = np.where(100 * values <= (weak_below if weak_below is not None else -1), 0.4, 0.95)
    return cases, [dict(policy=dict(p=bool(rng.random() < c))) for c in chance]


def region(threshold=5.0):
    return dict(
        one_quantity=[
            dict(
                quantity=NAMES[0],
                threshold=threshold,
                at_or_below=dict(n=100, percent=40.0),
                above=dict(n=700, percent=95.0),
                chi_square=300.0,
            )
        ]
    )


def test_a_real_region_is_confirmed_on_fresh_scenes():
    assert NAMES[0] == "object height (cm)"
    got = replicate.confirm(region(), *fresh(1, weak_below=5.0))
    assert (
        got["confirmed"] == 1
        and got["tested"][0]["fresh"]["weaker_side"]["percent"]
        < 60
        < got["tested"][0]["fresh"]["other_side"]["percent"]
    )


def test_a_region_that_was_luck_is_not_confirmed():
    got = replicate.confirm(region(), *fresh(2))
    assert got["confirmed"] == 0 and got["tested"][0]["confirmed"] is False
