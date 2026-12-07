"""Checker v1 stage 2: geometry of a v1 spec against its task contract and the size references. Standard library only.
Every check is reported by name: True, False, or None when a size reference is missing (which never counts as a pass).
"""
import math
from dataclasses import dataclass

from scenespec.geometry import FIT_CLEARANCE_M, GRIPPER_MAX_WIDTH_M, START_GAP_M, TARGET_KIND, WALL_M, _has_values, _in_range

OBJECT_GAP_M = 0.01             # two objects' footprints are at least this far apart at the start
PLACE_GAP_M = 0.01              # two task objects are set down side by side with this gap between their footprints
CENTRE_MARGIN_M = 0.01          # on a surface, a set-down object's centre is at least this far inside the edge


@dataclass(frozen=True)
class ContractV1:
    """What the task fixes, outside the model's output. `objects` are (name in the sentence, size reference key)
    pairs for everything on the table; `task` the names that go to the target."""
    objects: tuple
    task: tuple
    target: str
    relation: str
    target_name: str


def half_extents(o):
    """Half extents along world x and y of an object's footprint at its yaw."""
    lx, ly, _ = o.size_m
    c, s = abs(math.cos(o.yaw_rad)), abs(math.sin(o.yaw_rad))
    return (lx * c + ly * s) / 2, (lx * s + ly * c) / 2


def corners(o, grow=0.0):
    lx, ly, _ = o.size_m
    c, s = math.cos(o.yaw_rad), math.sin(o.yaw_rad)
    return [(o.xy_m[0] + c * a * (lx / 2 + grow) - s * b * (ly / 2 + grow), o.xy_m[1] + s * a * (lx / 2 + grow) + c * b * (ly / 2 + grow)) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def footprints_apart(a, b, gap):
    """True when the two rectangles are at least `gap` apart (separating axis test on rectangles grown by gap / 2)."""
    pa, pb = corners(a, gap / 2), corners(b, gap / 2)
    for o in (a, b):
        for axis in ((math.cos(o.yaw_rad), math.sin(o.yaw_rad)), (-math.sin(o.yaw_rad), math.cos(o.yaw_rad))):
            da, db = [p[0] * axis[0] + p[1] * axis[1] for p in pa], [p[0] * axis[0] + p[1] * axis[1] for p in pb]
            if max(da) < min(db) or max(db) < min(da):
                return True
    return False


def fits_alone(o, t):
    lx, ly, _ = o.size_m
    if t.kind == "container":
        inner = t.half_m - FIT_CLEARANCE_M
        ex, ey = half_extents(o)
        return math.hypot(lx, ly) / 2 <= inner if t.footprint == "round" else (ex <= inner and ey <= inner)
    return min(lx, ly) / 2 <= t.half_m


def placements(spec):
    """Where each task object is set down, as (dx, dy) from the target's centre, in pick order; None when the task
    objects do not fit the target together. One object goes to the centre. Two go side by side at their own yaw,
    along x or along y (the first that fits), with PLACE_GAP_M between their footprints."""
    t, task = spec.target, [spec.by_name(n) for n in spec.task_objects]
    if len(task) == 1:
        return [(0.0, 0.0)] if fits_alone(task[0], t) else None
    if not all(fits_alone(o, t) for o in task):
        return None
    a, b = task
    for axis in (0, 1):
        ea, eb, ca, cb = half_extents(a)[axis], half_extents(b)[axis], half_extents(a)[1 - axis], half_extents(b)[1 - axis]
        width = 2 * ea + 2 * eb + PLACE_GAP_M
        oa, ob = -width / 2 + ea, width / 2 - eb
        if t.kind == "container":
            inner = t.half_m - FIT_CLEARANCE_M
            ok = (max(math.hypot(abs(oa) + ea, ca), math.hypot(abs(ob) + eb, cb)) <= inner) if t.footprint == "round" else (width / 2 <= inner and max(ca, cb) <= inner)
        else:
            ok = max(abs(oa), abs(ob)) + CENTRE_MARGIN_M <= t.half_m
        if ok:
            return [(oa, 0.0), (ob, 0.0)] if axis == 0 else [(0.0, oa), (0.0, ob)]
    return None


def check_geometry(spec, contract, sizes):
    """{check name: True | False | None} for stage 2 of checker v1."""
    t = spec.target
    key = dict(contract.objects)
    outer = (t.half_m + (WALL_M if t.kind == "container" else 0.0)) * (math.sqrt(2) if t.footprint == "square" else 1.0)
    checks = {"objects_match_the_sentence": sorted(o.name for o in spec.objects) == sorted(key),
              "task_objects_match_the_sentence": sorted(spec.task_objects) == sorted(contract.task),
              "kind_matches_relation": t.kind == TARGET_KIND[contract.relation]}
    task = [spec.by_name(n) for n in spec.task_objects]
    checks["graspable_width"] = all(o.size_m[1] <= GRIPPER_MAX_WIDTH_M for o in task)
    refs = [sizes["objects"].get(key.get(o.name)) for o in spec.objects]
    checks["object_sizes_plausible"] = None if any(r is None or not _has_values(r["low"], r["high"]) for r in refs) else all(
        all(_in_range(v, lo, hi) for v, lo, hi in zip(sorted(o.size_m), r["low"], r["high"])) for o, r in zip(spec.objects, refs))
    ref = sizes["targets"].get(contract.target_name)
    checks["target_size_plausible"] = None if ref is None or not _has_values(ref["half_m"], ref["height_m"]) else (_in_range(t.half_m, *ref["half_m"]) and _in_range(t.height_m, *ref["height_m"]))
    checks["objects_do_not_overlap"] = all(footprints_apart(a, b, OBJECT_GAP_M) for i, a in enumerate(spec.objects) for b in spec.objects[i + 1:])
    checks["nothing_overlaps_the_target_at_start"] = all(math.dist(o.xy_m, t.xy_m) - math.hypot(o.size_m[0], o.size_m[1]) / 2 - outer >= START_GAP_M for o in spec.objects)
    checks["each_task_object_fits_target"] = all(fits_alone(o, t) for o in task)
    checks["task_objects_fit_together"] = placements(spec) is not None
    return checks
