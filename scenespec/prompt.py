"""The prompt a model answers with a scene spec. One user turn; the same text is used for inference and training.
Standard library only.
"""
from scenespec.geometry import FIT_CLEARANCE_M, GRIPPER_MAX_WIDTH_M
from scenespec.spec import SIZE_M, SPEC_VERSION, TARGET_HALF_M, TARGET_HEIGHT_M, X_M, Y_M, YAW_RAD

RELATION_WORDS = {"in": "inside", "on": "on top of"}
TEMPLATE = """You set up a tabletop scene for a robot arm simulator. The robot must pick up one object and put it {relation_words} one target.

Task: "{text}"
Object to move: {object}
Target: {target}
Goal: the object ends up {relation_words} the target.

Answer with one JSON object and nothing else: no explanation, no code fence. Use exactly these keys:

{{"version": {version},
 "object": {{"shape": "box", "size_m": [length, width, height], "xy_m": [x, y], "yaw_rad": yaw}},
 "target": {{"kind": "container" or "surface", "footprint": "square" or "round", "half_m": half_width_or_radius, "height_m": height, "xy_m": [x, y]}}}}

Rules:
- All lengths are metres. Give the object and the target the sizes they have in real life.
- The object is the box that encloses it. size_m is its full length, width and height as it rests on the table, each from {size_lo} to {size_hi}. The gripper closes across the width, so the width is at most {grip}.
- xy_m is a centre on the table: x from {x_lo} to {x_hi}, y from {y_lo} to {y_hi}. yaw_rad is from {yaw_lo} to {yaw_hi}.
- For "inside", the target is a "container": half_m is its inner half-width or radius ({half_lo} to {half_hi}), height_m its wall height ({height_lo} to {height_hi}). The object must fit inside with {clearance} to spare on every side.
- For "on top of", the target is a "surface": a solid block of that half-width or radius and that height.
- At the start the object stands on the table, clear of the target."""


def build_prompt(text, contract):
    """The user message for one task. `contract` has object, target and relation."""
    return TEMPLATE.format(text=text, object=contract["object"], target=contract["target"], relation_words=RELATION_WORDS[contract["relation"]], version=SPEC_VERSION,
                           size_lo=SIZE_M[0], size_hi=SIZE_M[1], grip=GRIPPER_MAX_WIDTH_M, x_lo=X_M[0], x_hi=X_M[1], y_lo=Y_M[0], y_hi=Y_M[1],
                           yaw_lo=round(YAW_RAD[0], 2), yaw_hi=round(YAW_RAD[1], 2), half_lo=TARGET_HALF_M[0], half_hi=TARGET_HALF_M[1],
                           height_lo=TARGET_HEIGHT_M[0], height_hi=TARGET_HEIGHT_M[1], clearance=FIT_CLEARANCE_M)
