"""Baseline (a): a deterministic template. It reads the label with the rule parser and fills in sizes from
rl-gym's noun tables, with fixed positions. No model, no size references. Standard library only.
"""
from scenespec.sim.src.rlgym.container import LEGACY, ROUND
from scenespec.spec import ObjectSpec, SceneSpec, TargetSpec, dump_spec
from scenespec.tasks.parse import require_supported

OBJECT_XY, TARGET_XY = (0.50, -0.12), (0.50, 0.15)
# rl-gym's SHAPES (sim_replay.py), as full box extents: length, width, height. A capsule lies along its length.
NOUN_BOX_M = {"block": (0.05, 0.05, 0.05), "cube": (0.05, 0.05, 0.05), "marker": (0.128, 0.018, 0.018), "pen": (0.132, 0.012, 0.012), "toy": (0.07, 0.07, 0.07),
              "plate": (0.18, 0.18, 0.016), "bottle": (0.06, 0.06, 0.18), "container": (0.06, 0.06, 0.16), "cup": (0.07, 0.07, 0.09), "can": (0.066, 0.066, 0.12)}
DEFAULT_BOX_M = (0.06, 0.06, 0.06)          # rl-gym's fallback for a noun it does not know
SUPPORT_HALF_M = 0.08                       # rl-gym's fixed flat support
SUPPORT_HEIGHT_M = {"plate": 0.016}
DEFAULT_SUPPORT_HEIGHT_M = 0.06


def template_spec(text):
    """The template's spec for a label, as JSON text. Raises ValueError for a label outside scope v0."""
    task = require_supported(text)
    size = next((box for noun, box in NOUN_BOX_M.items() if noun in task.object_phrase), DEFAULT_BOX_M)     # substring match, as rl-gym's shape_for
    footprint = "round" if task.target in ROUND else "square"
    if task.relation == "in":
        target = TargetSpec("container", footprint, LEGACY["dest_half"], LEGACY["dest_height"], TARGET_XY)
    else:
        target = TargetSpec("surface", footprint, SUPPORT_HALF_M, SUPPORT_HEIGHT_M.get(task.target, DEFAULT_SUPPORT_HEIGHT_M), TARGET_XY)
    return dump_spec(SceneSpec(ObjectSpec("box", size, OBJECT_XY, 0.0), target))
