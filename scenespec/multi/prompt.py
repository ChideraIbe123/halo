"""The prompt a model answers with a v1 scene spec, and the few-shot version of it. Standard library only."""
from scenespec.geometry import FIT_CLEARANCE_M, GRIPPER_MAX_WIDTH_M
from scenespec.multi.geometry import OBJECT_GAP_M
from scenespec.multi.spec import SPEC_VERSION
from scenespec.spec import SIZE_M, TARGET_HALF_M, TARGET_HEIGHT_M, X_M, Y_M, YAW_RAD

RELATION_WORDS = {"in": "inside", "on": "on top of"}
# Written once on 2026-12-07, before any v1 row or score existed.
TEMPLATE = """You set up a tabletop scene for a robot arm simulator. Several objects are on the table. The robot must pick up {how_many} and put {them} {relation_words} one target. Every other object stays where it is.

Task: "{text}"
Objects on the table: {objects}
{to_move}: {task}
Target: {target}
Goal: {goal} {relation_words} the target.

Answer with one JSON object and nothing else: no explanation, no code fence. Use exactly these keys:

{{"version": {version},
 "objects": [{{"name": name, "shape": "box", "size_m": [length, width, height], "xy_m": [x, y], "yaw_rad": yaw}}, ...],
 "target": {{"kind": "container" or "surface", "footprint": "square" or "round", "half_m": half_width_or_radius, "height_m": height, "xy_m": [x, y]}},
 "task_objects": [names of the objects to move]}}

Rules:
- "objects" holds every object on the table once, with the name written above. "task_objects" holds the names of the objects to move.
- All lengths are metres. Give every object and the target the sizes they have in real life.
- An object is the box that encloses it. size_m is its full length, width and height as it rests on the table, each from {size_lo} to {size_hi}. The gripper closes across the width, so the width of an object to move is at most {grip}.
- xy_m is a centre on the table: x from {x_lo} to {x_hi}, y from {y_lo} to {y_hi}. yaw_rad is from {yaw_lo} to {yaw_hi}.
- For "inside", the target is a "container": half_m is its inner half-width or radius ({half_lo} to {half_hi}), height_m its wall height ({height_lo} to {height_hi}). An object to move must fit inside with {clearance} to spare on every side.
- For "on top of", the target is a "surface": a solid block of that half-width or radius and that height.
- Two objects to move must fit {relation_words} the target side by side.
- At the start every object stands on the table, clear of the target, and no two objects touch: leave at least {gap} between them."""
FEWSHOT_HEAD = "Here are {n} solved examples of the task, each with its answer. Then answer the last one in the same way.\n\n"


def build_prompt(text, contract):
    """`contract`: dict(objects=[names], task=[names], target=phrase, relation)."""
    two = len(contract["task"]) == 2
    return TEMPLATE.format(text=text, objects=", ".join(contract["objects"]), task=", ".join(contract["task"]), target=contract["target"], relation_words=RELATION_WORDS[contract["relation"]],
                           how_many="two of them" if two else "one of them", them="them" if two else "it", to_move="Objects to move" if two else "Object to move",
                           goal="both objects end up" if two else "the object ends up", version=SPEC_VERSION, size_lo=SIZE_M[0], size_hi=SIZE_M[1], grip=GRIPPER_MAX_WIDTH_M, x_lo=X_M[0], x_hi=X_M[1],
                           y_lo=Y_M[0], y_hi=Y_M[1], yaw_lo=round(YAW_RAD[0], 2), yaw_hi=round(YAW_RAD[1], 2), half_lo=TARGET_HALF_M[0], half_hi=TARGET_HALF_M[1], height_lo=TARGET_HEIGHT_M[0],
                           height_hi=TARGET_HEIGHT_M[1], clearance=FIT_CLEARANCE_M, gap=OBJECT_GAP_M)


def build_fewshot_prompt(text, contract, examples):
    """One user turn: the solved examples (each the full v1 prompt and its verified answer), then the task."""
    shots = "".join(f"Example {k + 1}\n{build_prompt(e['text'], e['contract'])}\n\nAnswer:\n{e['answer']}\n\n" for k, e in enumerate(examples))
    return FEWSHOT_HEAD.format(n=len(examples)) + shots + "Now the task to answer\n" + build_prompt(text, contract)
