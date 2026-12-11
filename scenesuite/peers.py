"""Where a subject is worse than its peers by more than training seed explains.

A subject is one policy or the seeds of one recipe; the yardstick is a set of peer policies with none of the
subject's in it. Per scene, excess = share of the yardstick that solves it minus share of the subject that solves it.
For each scene quantity and each threshold (37 quantiles from the 5th to the 95th percentile, at least MIN_SIDE scenes
on each side):
    z = (mean excess at or below - mean excess above) / sqrt(variance of excess * (1/n below + 1/n above))
A quantity's finding is its threshold with the largest |z|; its weaker side is the side with the larger mean excess.
The noise floor is what peers show among themselves: every `size` of them taken as a subject against the rest, the
mean of their largest |z| plus SIGMAS standard deviations. The rule was frozen before the second blind test.
"""

import itertools

import numpy as np

from scenesuite.features import FEATURES
from scenesuite.regions import MIN_SIDE

SIGMAS = 3.0
NAMES = list(FEATURES)


class Pool:
    """One pool's scenes: the quantities, every policy's outcome, and every threshold the search tries."""

    def __init__(self, x, wins):
        self.x, self.wins, self.n = x, wins, len(x)
        which, cuts, masks = [], [], []
        for k in range(x.shape[1]):
            for t in np.unique(np.quantile(x[:, k], np.linspace(0.05, 0.95, 37))):
                low = x[:, k] <= t
                if MIN_SIDE <= low.sum() <= self.n - MIN_SIDE:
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
        return (low / self.n_low - (excess.sum() - low) / (self.n - self.n_low)) / np.sqrt(
            spread * (1 / self.n_low + 1 / (self.n - self.n_low))
        )

    def top(self, subject, yardstick):
        """The subject's largest |z| over all quantities and thresholds."""
        return float(np.abs(self.z(self.share(yardstick) - self.share(subject))).max())

    def findings(self, subject, yardstick, floor):
        """One finding per quantity whose best threshold is above the floor, first-ranked first."""
        ours, theirs = self.share(subject), self.share(yardstick)
        z, found = self.z(theirs - ours), []
        side = lambda m: dict(
            n=int(m.sum()),
            subject_percent=round(100 * float(ours[m].mean()), 1),
            normal_percent=round(100 * float(theirs[m].mean()), 1),
        )  # noqa: E731
        for k, name in enumerate(NAMES):
            mine = np.flatnonzero(self.which == k)
            if not len(mine):
                continue
            j = mine[np.abs(z[mine]).argmax()]
            if abs(z[j]) > floor:
                low = self.masks[j] > 0
                found.append(
                    dict(
                        quantity=name,
                        threshold=round(float(self.cuts[j]), 1),
                        weaker_side="low" if z[j] > 0 else "high",
                        z=round(float(abs(z[j])), 2),
                        at_or_below=side(low),
                        above=side(~low),
                    )
                )
        return sorted(found, key=lambda f: -f["z"])


def null_values(pool, normals, size):
    """The largest |z| of every `size` normal policies taken as a subject, against the rest of `normals`."""
    return [
        pool.top(list(subject), [c for c in normals if c not in subject])
        for subject in itertools.combinations(normals, size)
    ]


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


def pool_of(cases, rows, policies):
    """A Pool over undisturbed scenes: `cases` carry the scene quantities, `rows` the policies' outcomes."""
    x = np.array([[fn(c["scene"]) for fn in FEATURES.values()] for c in cases])
    return Pool(x, {p: np.array([float(bool(r["policy"].get(p))) for r in rows]) for p in policies})


def compare(pool, subject, peers):
    """What the subject shows against its peers and whether it is more than the peers show among themselves."""
    values = null_values(pool, peers, len(subject))
    floor = floor_of(values)
    return dict(
        subject=list(subject),
        peers=list(peers),
        scenes=pool.n,
        floor=round(floor, 2),
        peers_largest=round(max(values), 2),
        peers_mean=round(float(np.mean(values)), 2),
        subject_largest=round(pool.top(list(subject), list(peers)), 2),
        subject_percent=round(100 * float(pool.share(subject).mean()), 1),
        peers_percent=round(100 * float(pool.share(peers).mean()), 1),
        findings=pool.findings(list(subject), list(peers), floor),
    )
