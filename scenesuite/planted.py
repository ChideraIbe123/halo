"""Planted weaknesses: does the comparison with peers name what a training recipe left out?

The recipes of the blind tests (`data/planted.json`) each leave out of training every scene on one side of one scene
quantity. This scores them on any pool of undisturbed scenes with the rule of `peers`, frozen before the second blind
test: a recipe's two seeds against the ten normal seeds, and the floor from the normal seeds among themselves.
"""

import json
from pathlib import Path

import numpy as np

from scenesuite import peers
from scenesuite.features import from_spec
from scenesuite.tasks import REPO

PLANTED = json.loads((Path(__file__).resolve().parent / "data" / "planted.json").read_text())
NORMALS = PLANTED["normals"]
NEUTRAL = (REPO / "scenespec" / "policy" / "neutral_v0.jsonl", REPO / "scenespec" / "policy" / "neutral2_v0.jsonl")


def everyone():
    """Every policy a planted-weakness run needs."""
    return NORMALS + [seed for recipe in PLANTED["recipes"] for seed in recipe["seeds"]]


def score(pool):
    """Every recipe on one pool: what the planting did there and what the rule says, and the false alarms on the
    normal seeds (each pair in turn held out of the floor)."""
    floor = peers.floor_of(peers.null_values(pool, NORMALS, 2))
    recipes = []
    for recipe in PLANTED["recipes"]:
        column = pool.x[:, peers.NAMES.index(recipe["quantity"])]
        inside = column <= recipe["threshold"] if recipe["side"] == "low" else column >= recipe["threshold"]
        ours, theirs = pool.share(recipe["seeds"]), pool.share(NORMALS)
        rate = lambda share, mask: round(100 * float(share[mask].mean()), 1) if mask.any() else None  # noqa: E731
        found = pool.findings(recipe["seeds"], NORMALS, floor)
        named = peers.is_named(found, recipe)
        recipes.append(
            dict(
                name=recipe["name"],
                quantity=recipe["quantity"],
                side=recipe["side"],
                threshold=recipe["threshold"],
                scenes_inside=int(inside.sum()),
                inside=dict(planted=rate(ours, inside), normal=rate(theirs, inside)),
                outside=dict(planted=rate(ours, ~inside), normal=rate(theirs, ~inside)),
                largest_z=round(pool.top(recipe["seeds"], NORMALS), 2),
                findings=found,
                result="found and named" if named else ("flagged, not named" if found else "missed"),
            )
        )
    alarms = [
        dict(pair=pair, floor=round(floor_without, 2), findings=found)
        for pair, floor_without, found in peers.false_alarms(pool, NORMALS, 2)
        if found
    ]
    return dict(
        scenes=pool.n,
        floor=round(floor, 2),
        normal_percent={p: round(100 * float(pool.wins[p].mean()), 1) for p in NORMALS},
        recipes=recipes,
        named=sum(r["result"] == "found and named" for r in recipes),
        flagged=sum(r["result"] == "flagged, not named" for r in recipes),
        normal_pairs=len(NORMALS) * (len(NORMALS) - 1) // 2,
        normal_pairs_with_a_finding=len(alarms),
        false_alarms=alarms,
    )


def lines(result):
    """A planted-weakness score as text lines, the recipes ordered by how much the planting cost inside its region."""
    cost = lambda r: -1.0 if r["inside"]["planted"] is None else r["inside"]["normal"] - r["inside"]["planted"]  # noqa: E731
    out = [
        f"{result['scenes']} undisturbed scenes the scripted controller solves; normal seeds solve {min(result['normal_percent'].values())}% to "
        f"{max(result['normal_percent'].values())}%; noise floor {result['floor']}.",
        f"Named {result['named']} of {len(result['recipes'])} recipes, flagged without naming {result['flagged']}; "
        f"{result['normal_pairs_with_a_finding']} of {result['normal_pairs']} pairs of normal seeds get a finding.",
        "",
        f"{'left out of training':46} {'scenes inside':>13} {'planted':>8} {'normal':>7} {'cost':>6}  {'z':>6}  result",
    ]
    for r in sorted(result["recipes"], key=cost, reverse=True):
        what = f"{r['quantity']} {'<=' if r['side'] == 'low' else '>='} {r['threshold']:g}"
        if r["inside"]["planted"] is None:
            out.append(
                f"{what[:46]:46} {0:13} {'':>8} {'':>7} {'':>6}  {r['largest_z']:6.2f}  {r['result']} (no scene of this pool lies in the region)"
            )
            continue
        first = r["findings"][0] if r["findings"] else None
        said = (
            f": {first['quantity']} {'<=' if first['weaker_side'] == 'low' else '>'} {first['threshold']}"
            if first
            else ""
        )
        out.append(
            f"{what[:46]:46} {r['scenes_inside']:13} {r['inside']['planted']:7.1f}% {r['inside']['normal']:6.1f}% {cost(r):6.1f}  {r['largest_z']:6.2f}  {r['result']}{said}"
        )
    for alarm in result["false_alarms"]:
        f = alarm["findings"][0]
        out.append(
            f"false alarm: {', '.join(alarm['pair'])}: {f['quantity']} {'<=' if f['weaker_side'] == 'low' else '>'} {f['threshold']} (z {f['z']} against a floor of {alarm['floor']})"
        )
    return out


def pool_of_run(cases, rows):
    """The pool of one run's undisturbed scenes with every planted and normal policy's outcome."""
    return peers.pool_of(cases, rows, everyone())


def neutral_pool(rows):
    """The pool of the team's two neutral tests (scenes no model wrote), from the runner's rows for them."""
    specs = {}
    for path in NEUTRAL:
        specs.update(
            (scene["id"], scene["spec"]) for scene in map(json.loads, filter(str.strip, path.read_text().splitlines()))
        )
    solved = [r for r in rows if r.get("scripted")]
    return peers.pool_of([dict(scene=from_spec(specs[r["id"]])) for r in solved], solved, everyone())


def in_any_pool(scores):
    """Per recipe over several pools, as the blind test's protocol counts: named when at least one pool names it,
    flagged when none names it and at least one has a finding."""
    out = {}
    for recipe in PLANTED["recipes"]:
        results = [next(r["result"] for r in score["recipes"] if r["name"] == recipe["name"]) for score in scores]
        out[recipe["name"]] = (
            "found and named"
            if "found and named" in results
            else ("flagged, not named" if "flagged, not named" in results else "missed")
        )
    return out
