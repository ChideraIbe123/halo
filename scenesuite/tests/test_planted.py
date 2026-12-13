"""The planted-weakness score on made-up outcomes: a recipe whose region is weak is named, the rest are missed."""

import numpy as np

from scenesuite import peers, planted

NAMES = peers.NAMES


def made_up(seed, weak=None, drop=0.4, scenes=1000):
    """A pool where every policy solves a scene with the scene's own chance, and the seeds of the recipe named
    `weak` lose `drop` of it inside their left-out region."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, (scenes, len(NAMES)))
    hard = rng.uniform(0.8, 1.0, scenes)
    wins = {name: (rng.random(scenes) < hard).astype(float) for name in planted.everyone()}
    for recipe in planted.PLANTED["recipes"]:
        if recipe["name"] == weak:
            column = x[:, NAMES.index(recipe["quantity"])]
            inside = column <= recipe["threshold"] if recipe["side"] == "low" else column >= recipe["threshold"]
            for name in recipe["seeds"]:
                wins[name] = (rng.random(scenes) < hard - drop * inside).astype(float)
    return peers.Pool(x, wins)


def test_every_recipe_has_two_seeds_and_the_normal_recipe_ten():
    assert len(planted.NORMALS) == 10 and len(planted.everyone()) == 32 == len(set(planted.everyone()))
    assert all(
        r["quantity"] in NAMES and r["side"] in ("low", "high") and len(r["seeds"]) == 2
        for r in planted.PLANTED["recipes"]
    )


def test_the_weak_recipe_is_named_and_no_other():
    result = planted.score(made_up(0, weak="blind_hole2"))
    by_name = {r["name"]: r for r in result["recipes"]}
    assert by_name["blind_hole2"]["result"] == "found and named"
    assert by_name["blind_hole2"]["inside"]["normal"] - by_name["blind_hole2"]["inside"]["planted"] > 30
    assert result["named"] == 1 and sum(r["result"] == "missed" for r in result["recipes"]) >= 9
    assert result["normal_pairs"] == 45 and result["normal_pairs_with_a_finding"] <= 2


def test_nothing_planted_names_nothing():
    result = planted.score(made_up(1))
    assert result["named"] == 0 and result["flagged"] <= 1


def test_a_recipe_named_in_one_pool_counts_as_named():
    scores = [planted.score(made_up(2, scenes=600)), planted.score(made_up(0, weak="blind_hole2"))]
    anywhere = planted.in_any_pool(scores)
    assert anywhere["blind_hole2"] == "found and named" and len(anywhere) == 11
    assert sum(v == "found and named" for v in anywhere.values()) == 1
