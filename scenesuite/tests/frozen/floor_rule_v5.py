"""The rule of the second blind test (floor_v5.py): the search against normal policies, the noise floor from training
seed, and what counts as found. Frozen before any policy of the second test was trained; the hash of this file at
that moment is in results/floor_v5_protocol.json.

Why a second test. The first one (blind_v5.py) found and named 4 of 6 planted weaknesses, and showed two limits: the
search also reported differences between two normal policies that differ only in training seed, and a quantity that
does not vary inside one task cannot be named from that task.

Protocol, fixed on 2026-12-10 before training:

Policies (the first test's training pile and the team's training code, unchanged):
- ten normal policies, seeds 0 to 9, trained on every recorded scene (seeds 0 and 1 exist from the first test);
- eleven planted recipes, two seeds each (0 and 1). Recipes 1 to 6 are the first test's (their seed 0 exists).
  Recipes 7 to 11 take the five quantities the first draw left over, in the order of the list, each with a side drawn
  by code (seed HOLE_SEED_2) and the first test's rule: every scene on that side of the pile's 30th or 70th
  percentile is left out of training.

Pools (only scenes the scripted controller solves):
- marker_in_mug and spoon_on_plate: the undisturbed scenes of the two suites, as in the first test;
- broad: the team's two neutral tests together, 1,000 scenes no model wrote, each a different object, 18 kinds of
  target.

Search. A subject is one policy or the two seeds of one recipe; a yardstick is a set of normal policies with none of
the subject's in it. Per scene, excess = share of the yardstick that solves it minus share of the subject that solves
it. For each of the thirteen quantities and each threshold of the first search's grid (37 quantiles from the 5th to
the 95th percentile, at least MIN_SIDE scenes on each side):
    z = (mean excess at or below - mean excess above) / sqrt(variance of excess in the pool * (1/n below + 1/n above))
A quantity's finding is its threshold with the largest |z|; its weaker side is the side with the larger mean excess.

Noise floor, per pool. Every pair of normal policies is a subject with the other eight as yardstick; a pair's value is
its largest |z| over all quantities and thresholds. The floor is the mean of the 45 values plus SIGMAS standard
deviations. (One policy at a time: each normal policy against the other nine, ten values, same formula.)

Result per planted recipe. Subject: its two seeds; yardstick: the ten normal policies. In each pool the findings above
that pool's floor are ranked by |z|.
    found and named     in at least one pool the first-ranked finding is the planted quantity and its weaker side is
                        the planted side
    flagged, not named  not named, but at least one pool has a finding above the floor
    missed              no pool has a finding above the floor

False alarms. Each pair of normal policies in turn is treated as a subject the floor has not seen: the floor is
recomputed from the other eight alone (28 pairs, each against the remaining six) and the pair is searched against
those eight. A false alarm is any finding above that floor. Reported per pool and for any pool.

Also reported, not part of the result above: each seed alone against the one-policy floor; the first test's rule
unchanged (scenes both first controls solve) for every planted policy and, as its false alarms, for the normal
policies of seeds 2 to 9; per recipe and pool how many scenes lie in the planted region and how the planted and the
normal policies do inside and outside it (whether the planting made a weakness at all).

What is untouched. Nothing about recipes 7 to 11 existed when this file was frozen. For recipes 1 to 6 the first
seed's results under the first rule were known; their second seeds did not exist. The floor uses normal policies only.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slices_v5 as S  # noqa: E402
from scene_quantities import FEATURES  # noqa: E402

HOLE_SEED_2, SIGMAS = 20261213, 3.0
NORMALS = [f"blind_control_s{k}" for k in range(10)]
NAMES = list(FEATURES)


class Pool:
    """One pool's scenes: the quantities, every policy's outcome, and every threshold the search tries."""

    def __init__(self, x, wins):
        self.x, self.wins, self.n = x, wins, len(x)
        which, cuts, masks = [], [], []
        for k in range(x.shape[1]):
            for t in np.unique(np.quantile(x[:, k], np.linspace(0.05, 0.95, 37))):
                low = x[:, k] <= t
                if S.MIN_SIDE <= low.sum() <= self.n - S.MIN_SIDE:
                    which.append(k)
                    cuts.append(float(t))
                    masks.append(low)
        self.which, self.cuts, self.masks = np.array(which), np.array(cuts), np.array(masks, dtype=float)
        self.n_low = self.masks.sum(axis=1)

    def share(self, policies):
        """Per scene, the share of these policies that solve it."""
        return np.mean([self.wins[p] for p in policies], axis=0)

    def z(self, excess):
        spread = excess.var(ddof=1)
        if spread <= 0:
            return np.zeros(len(self.which))
        low = self.masks @ excess
        return (low / self.n_low - (excess.sum() - low) / (self.n - self.n_low)) / np.sqrt(spread * (1 / self.n_low + 1 / (self.n - self.n_low)))

    def top(self, subject, yardstick):
        """The subject's largest |z| over all quantities and thresholds."""
        return float(np.abs(self.z(self.share(yardstick) - self.share(subject))).max())

    def findings(self, subject, yardstick, floor):
        """One finding per quantity whose best threshold is above the floor, first-ranked first."""
        ours, theirs = self.share(subject), self.share(yardstick)
        z, found = self.z(theirs - ours), []
        side = lambda m: dict(n=int(m.sum()), subject_percent=round(100 * float(ours[m].mean()), 1), normal_percent=round(100 * float(theirs[m].mean()), 1))  # noqa: E731
        for k, name in enumerate(NAMES):
            mine = np.flatnonzero(self.which == k)
            if not len(mine):
                continue
            j = mine[np.abs(z[mine]).argmax()]
            if abs(z[j]) > floor:
                low = self.masks[j] > 0
                found.append(dict(quantity=name, threshold=round(float(self.cuts[j]), 1), weaker_side="low" if z[j] > 0 else "high", z=round(float(abs(z[j])), 2),
                                  at_or_below=side(low), above=side(~low)))
        return sorted(found, key=lambda f: -f["z"])


def null_values(pool, normals, size):
    """The largest |z| of every `size` normal policies taken as a subject, against the rest of `normals`."""
    return [pool.top(list(subject), [c for c in normals if c not in subject]) for subject in itertools.combinations(normals, size)]


def floor_of(values):
    return float(np.mean(values) + SIGMAS * np.std(values, ddof=1))


def is_named(found, hole):
    return bool(found and found[0]["quantity"] == hole["quantity"] and found[0]["weaker_side"] == hole["side"])


def result_of(found_by_pool, hole):
    """The recipe's result from its findings above the floor in every pool."""
    if any(is_named(found, hole) for found in found_by_pool.values()):
        return "found and named"
    return "flagged, not named" if any(found_by_pool.values()) else "missed"


def false_alarms(pool, normals, size):
    """Each `size` normal policies in turn as a subject the floor has not seen: [(subject, floor, findings above it)]."""
    out = []
    for subject in itertools.combinations(normals, size):
        rest = [c for c in normals if c not in subject]
        floor = floor_of(null_values(pool, rest, size))
        out.append((list(subject), floor, pool.findings(list(subject), rest, floor)))
    return out
