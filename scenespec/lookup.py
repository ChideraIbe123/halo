"""Baseline (a2): a real-size lookup. Like the template, but sizes come from a table of real dimensions keyed by
object and target name, and the object's pose is chosen so it can be grasped and fits. Standard library only.

The table holds only names seen in training, so an unseen object falls back to the template's default box.
"""
from scenespec.geometry import FIT_CLEARANCE_M, GRIPPER_MAX_WIDTH_M
from scenespec.sim.src.rlgym.container import ROUND
from scenespec.spec import SIZE_M, TARGET_HALF_M, TARGET_HEIGHT_M, ObjectSpec, SceneSpec, TargetSpec, dump_spec
from scenespec.tasks.parse import require_supported
from scenespec.template import DEFAULT_BOX_M, DEFAULT_SUPPORT_HEIGHT_M, OBJECT_XY, SUPPORT_HALF_M, TARGET_XY

DEFAULT_CONTAINER = (0.07, 0.06)        # half-width and wall height where the table has no entry: rl-gym's fixed container


def _clamp(value, bounds):
    return min(bounds[1], max(bounds[0], value))


def _poses(a, b, c):
    """(length, width, height) ways to rest a box of sorted extents a <= b <= c: flat, on its side, standing."""
    return ((c, b, a), (c, a, b), (b, a, c))


def lookup_spec(text, table):
    """The lookup baseline's spec for a label, as JSON text. Raises ValueError for a label outside scope v0."""
    task = require_supported(text)
    entry = table["objects"].get(task.object)
    extents = sorted(_clamp(DEFAULT_BOX_M[0] if v is None else v, SIZE_M) for v in entry["size"]) if entry else list(DEFAULT_BOX_M)
    entry = table["targets"].get(task.target) or {}
    default_half, default_height = DEFAULT_CONTAINER if task.relation == "in" else (SUPPORT_HALF_M, DEFAULT_SUPPORT_HEIGHT_M)
    half = _clamp(entry.get("half_m") or default_half, TARGET_HALF_M)
    height = _clamp(entry.get("height_m") or default_height, TARGET_HEIGHT_M)
    fits = lambda lx, ly: task.relation == "on" or (lx ** 2 + ly ** 2) ** 0.5 / 2 <= half - FIT_CLEARANCE_M      # noqa: E731
    poses = _poses(*extents)
    size = next((p for p in poses if p[1] <= GRIPPER_MAX_WIDTH_M and fits(p[0], p[1])), poses[1])
    target = TargetSpec("container" if task.relation == "in" else "surface", "round" if task.target in ROUND else "square", half, height, TARGET_XY)
    return dump_spec(SceneSpec(ObjectSpec("box", tuple(size), OBJECT_XY, 0.0), target))
