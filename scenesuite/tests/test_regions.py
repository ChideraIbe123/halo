"""The weak-region search finds a planted threshold and reports nothing where failures are spread by chance."""

import numpy as np

from scenesuite import regions
from scenesuite.features import FEATURES

NAMES = list(FEATURES)


def test_best_threshold_recovers_a_planted_cut():
    rng = np.random.default_rng(0)
    values = rng.uniform(0, 10, 2000)
    ok = np.where(values <= 3.0, rng.random(2000) < 0.4, rng.random(2000) < 0.95)
    chi, p, cut, low, high = regions.best_threshold(values, ok)
    assert abs(cut - 3.0) < 0.4 and p < 1e-50
    assert low["percent"] < 50 < 90 < high["percent"]


def test_no_threshold_when_a_side_would_be_too_small():
    values = np.arange(30.0)
    assert regions.best_threshold(values, values > 3) is None


def test_chance_failures_are_seldom_reported():
    rng = np.random.default_rng(1)
    reported = 0
    for _ in range(40):
        ok = rng.random(1500) < 0.9
        for k in range(len(NAMES)):
            got = regions.best_threshold(rng.uniform(0, 1, 1500), ok)
            reported += bool(got and got[1] * len(NAMES) < regions.ALPHA)
    assert reported <= 2  # 520 searches at a corrected 0.001 each, the threshold chosen among 37
