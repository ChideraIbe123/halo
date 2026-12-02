"""Checker stage 2: geometry of a spec against its task contract and real-size references. Standard library only.

Every check is reported by name: True, False, or None when the references have nothing for that name. A missing
reference never counts as a pass.
"""
import math
from dataclasses import dataclass

from scenespec.spec import SIZE_M

GRIPPER_MAX_WIDTH_M = 0.075     # the Robotiq 2F-85 opens 0.085 m; the fingers need room on both sides
FIT_CLEARANCE_M = 0.01          # an object inside a container does not graze its walls
START_GAP_M = 0.02              # at the start the object's footprint is at least this far from the target's
WALL_M = 0.006                  # container wall thickness the compiler builds
SIZE_TOLERANCE = 0.0            # the reviewed references are ranges already: a size must lie inside its range
# Names stage 4 gives no verdict on. The simulated gripper cannot hold a lying rod under about 10 mm wide, which is
# most of the real range of these four. A method must not gain a stage 4 pass by writing them fatter.
STAGE4_UNSUPPORTED_OBJECTS = frozenset({"pen", "pencil", "straw", "chopstick"})
TARGET_KIND = {"in": "container", "on": "surface"}


@dataclass(frozen=True)
class Contract:
    """What the task fixes, outside the model's output. `object_name` / `target_name` key the size references."""
    object: str
    target: str
    relation: str
    object_name: str
    target_name: str


def _in_range(value, low, high):
    """Within the reference range widened by SIZE_TOLERANCE. A missing bound (None) is not checked."""
    return (low is None or value >= low * (1 - SIZE_TOLERANCE)) and (high is None or value <= high * (1 + SIZE_TOLERANCE))


def _has_values(*ranges):
    return any(v is not None for r in ranges for v in r)


def unsupported_reason(contract, sizes):
    """Why a task cannot be scored against these size references, or None when it can. Such a task is reported as
    unsupported; it is neither a pass nor a fail for any method. A reviewed reference states its own gripper
    rule; an unreviewed one is judged from its middle extent."""
    ref, target = sizes["objects"].get(contract.object_name), sizes["targets"].get(contract.target_name)
    if ref is not None and ref.get("rule") == "excluded":
        return "object_excluded_by_review"
    if ref is None or not _has_values(ref["low"], ref["high"]):
        return "no_object_size_reference"
    if target is None or not _has_values(target["half_m"], target["height_m"]):
        return "no_target_size_reference"
    too_wide = ref["rule"] == "object_too_wide_for_gripper" if "rule" in ref else ref["low"][1] is not None and ref["low"][1] > GRIPPER_MAX_WIDTH_M
    if too_wide:
        # lying at rest its two larger extents are horizontal, so a top-down grasp meets at least the middle one
        return "object_too_wide_for_gripper"
    if ref["high"][0] is not None and ref["high"][0] * (1 + SIZE_TOLERANCE) < SIZE_M[0]:
        return "object_thinner_than_spec_minimum"
    return None


def is_headline(contract, sizes):
    """False when the object's or the target's reference is low confidence: such a task is scored but kept out of
    the headline number. References without a confidence mark count as headline."""
    return all(sizes[role].get(name, {}).get("headline", True) for role, name in (("objects", contract.object_name), ("targets", contract.target_name)))


def footprint_half_extents(spec):
    """Half extents along world x and y of the object's footprint at its yaw."""
    lx, ly, _ = spec.object.size_m
    c, s = abs(math.cos(spec.object.yaw_rad)), abs(math.sin(spec.object.yaw_rad))
    return (lx * c + ly * s) / 2, (lx * s + ly * c) / 2


def check_geometry(spec, contract, sizes):
    """{check name: True | False | None} for stage 2. `sizes` is the frozen reference table:
    {"objects": {name: {"low": [a, b, c], "high": [a, b, c]}}, "targets": {name: {"half_m": [lo, hi], "height_m": [lo, hi]}}}
    with an object's extents sorted ascending."""
    o, t = spec.object, spec.target
    lx, ly, _ = o.size_m
    ex, ey = footprint_half_extents(spec)
    reach = math.hypot(lx, ly) / 2
    outer = t.half_m + (WALL_M if t.kind == "container" else 0.0)
    checks = {"kind_matches_relation": t.kind == TARGET_KIND[contract.relation], "graspable_width": ly <= GRIPPER_MAX_WIDTH_M}
    if t.kind == "container":
        inner = t.half_m - FIT_CLEARANCE_M
        checks["object_fits_target"] = reach <= inner if t.footprint == "round" else (ex <= inner and ey <= inner)
    else:
        checks["object_fits_target"] = min(lx, ly) / 2 <= t.half_m      # the object's narrow side rests fully on the support
    gap = math.dist(o.xy_m, t.xy_m) - reach - outer * (math.sqrt(2) if t.footprint == "square" else 1.0)
    checks["not_in_goal_at_start"] = gap >= START_GAP_M
    ref = sizes["objects"].get(contract.object_name)
    checks["object_size_plausible"] = None if ref is None or not _has_values(ref["low"], ref["high"]) else all(
        _in_range(v, lo, hi) for v, lo, hi in zip(sorted(o.size_m), ref["low"], ref["high"]))
    ref = sizes["targets"].get(contract.target_name)
    checks["target_size_plausible"] = None if ref is None or not _has_values(ref["half_m"], ref["height_m"]) else (
        _in_range(t.half_m, *ref["half_m"]) and _in_range(t.height_m, *ref["height_m"]))
    return checks
