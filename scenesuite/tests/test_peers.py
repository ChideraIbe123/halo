"""The comparison with peers: same numbers as the rule file frozen before the second blind test, a planted weakness
found, and peers that differ only by chance left alone."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from scenesuite import peers
from scenesuite.features import FEATURES

FROZEN = (
    Path(__file__).resolve().parent / "frozen" / "floor_rule_v5.py"
)  # with the two modules it imports, as they were
NAMES = list(FEATURES)


def made_up(seed, planted=None, scenes=900, policies=10):
    """Scene quantities and outcomes of `policies` peers plus a subject pair; `planted` = (quantity index, cut, drop)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, (scenes, len(NAMES)))
    hard = rng.uniform(0.75, 1.0, scenes)
    wins = {f"n{k}": (rng.random(scenes) < hard).astype(float) for k in range(policies)}
    for k in range(2):
        chance = hard.copy()
        if planted:
            chance[x[:, planted[0]] <= planted[1]] -= planted[2]
        wins[f"s{k}"] = (rng.random(scenes) < chance).astype(float)
    return x, wins


@pytest.fixture(scope="module")
def frozen():
    spec = importlib.util.spec_from_file_location("floor_rule_v5", FROZEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_rule_file_is_the_one_frozen_before_the_second_blind_test():
    record = json.loads(FROZEN.with_name("floor_v5_protocol.json").read_text())
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == record["sha256"]


def test_same_numbers_as_the_frozen_rule(frozen):
    x, wins = made_up(3, planted=(4, 30.0, 0.3))
    normals, subject = [f"n{k}" for k in range(10)], ["s0", "s1"]
    ours, theirs = peers.Pool(x, wins), frozen.Pool(x, wins)
    assert peers.null_values(ours, normals, 2) == frozen.null_values(theirs, normals, 2)
    floor = peers.floor_of(peers.null_values(ours, normals, 2))
    assert ours.findings(subject, normals, floor) == theirs.findings(subject, normals, floor)
    assert peers.SIGMAS == frozen.SIGMAS


def test_a_planted_weakness_is_named_with_its_side():
    x, wins = made_up(5, planted=(7, 35.0, 0.35))
    got = peers.compare(peers.Pool(x, wins), ["s0", "s1"], [f"n{k}" for k in range(10)])
    first = got["findings"][0]
    assert first["quantity"] == NAMES[7] and first["weaker_side"] == "low" and abs(first["threshold"] - 35.0) < 6
    assert got["subject_largest"] > got["floor"] > got["peers_largest"] * 0.8


def test_a_pair_with_nothing_planted_is_left_alone():
    alarms = 0
    for seed in range(12):
        x, wins = made_up(100 + seed)
        alarms += bool(peers.compare(peers.Pool(x, wins), ["s0", "s1"], [f"n{k}" for k in range(10)])["findings"])
    assert alarms <= 1
