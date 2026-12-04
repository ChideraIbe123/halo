"""The prompt a model answers with a scene spec. One user turn; the same text is used for inference and training.
Standard library only.
"""
import json
import re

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


HINT_TEMPLATE = """A robot task says: "{text}"
The object to move is: {object}

How big is this object in real life? Answer with one short line and nothing else, in this form:
about L x W x H cm
where L, W and H are its typical length, width and height in centimetres."""
# The revised hint question: one line of context about the setting, nothing about any single object, no sizes of objects.
HINT_CONTEXT = "Context: the object is a small household item or a toy on a table. A robot gripper that opens 7.5 cm picks it up. Animals and vehicles are toys."
HINT_VERSION = 1          # which hint question the two-pass mode asks: 0 is the plain one, 1 adds HINT_CONTEXT
HINT_LINE = "Size hint for the object, a first guess that may be wrong: {hint}"
# One adapter, two views: the last line of the prompt says whose answers the row was trained on.
VIEWS = ("teacher", "self")
VIEW_LINE = "view: {view}"
# Advantage-conditioned training: passing answers carry the first line, failed ones the second with their first failed check.
ADVANTAGE_POSITIVE = "Advantage: positive"
ADVANTAGE_NEGATIVE = "Advantage: negative, {cause}"


# The direct size question of the donor vote. Written once on 2026-12-04, before any score of it existed; it names no
# object and gives no example size. It gets the object phrase only, not the sentence.
SIZE_QUESTION = """What is the typical real-life size of this object: {object}

It is a small item on a table that a robot arm picks up. If it is an animal or a vehicle, it is a toy.

Answer with one line and nothing else, in this form:
L x W x H cm
where L, W and H are its length, width and height in centimetres, as numbers."""
_SIZE_LINE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:cm)?\s*[x×*]\s*(\d+(?:\.\d+)?)\s*(?:cm)?\s*[x×*]\s*(\d+(?:\.\d+)?)")


def build_size_question(object_phrase):
    return SIZE_QUESTION.format(object=object_phrase)


def read_size_line(answer):
    """The sorted size in metres from an answer to the size question: the last "L x W x H" in it, or None."""
    found = _SIZE_LINE.findall(answer or "")
    if not found:
        return None
    size = sorted(float(v) / 100.0 for v in found[-1])
    return size if size[0] > 0 else None


def build_hint_prompt(text, contract, version=None):
    """The first-pass question: the base model says in plain words how big the object of this task sentence is. The
    whole sentence is given, not the bare name, so "salt cellar" is read in context. No reference size is used."""
    question = HINT_TEMPLATE.format(text=text, object=contract["object"])
    return f"{HINT_CONTEXT}\n\n{question}" if (HINT_VERSION if version is None else version) == 1 else question


def clean_hint(answer):
    """The hint as it goes into the second prompt: the answer's first line, trimmed and cut to a short length."""
    lines = [line.strip() for line in (answer or "").splitlines() if line.strip()]
    return lines[0][:80] if lines else ""


def build_prompt(text, contract, hint=None, view=None, last_line=None):
    """The user message for one task. `contract` has object, target and relation. With `hint`, the two-pass prompt:
    the same message with the first pass's size guess as one more line under the goal. With `view`, the same message
    with a last line naming the view."""
    if last_line:          # for example "Advantage: positive", for an adapter trained with such a line
        return build_prompt(text, contract, hint, view) + "\n\n" + last_line
    if view:
        return build_prompt(text, contract, hint) + "\n\n" + VIEW_LINE.format(view=view)
    if hint:
        return build_prompt(text, contract).replace("\n\nAnswer with one JSON object", "\n" + HINT_LINE.format(hint=hint) + "\n\nAnswer with one JSON object", 1)
    return TEMPLATE.format(text=text, object=contract["object"], target=contract["target"], relation_words=RELATION_WORDS[contract["relation"]], version=SPEC_VERSION,
                           size_lo=SIZE_M[0], size_hi=SIZE_M[1], grip=GRIPPER_MAX_WIDTH_M, x_lo=X_M[0], x_hi=X_M[1], y_lo=Y_M[0], y_hi=Y_M[1],
                           yaw_lo=round(YAW_RAD[0], 2), yaw_hi=round(YAW_RAD[1], 2), half_lo=TARGET_HALF_M[0], half_hi=TARGET_HALF_M[1],
                           height_lo=TARGET_HEIGHT_M[0], height_hi=TARGET_HEIGHT_M[1], clearance=FIT_CLEARANCE_M)


CHECKER_RULES = f"""

How the answer is checked:
- Sizes must be realistic for this object and this target. Do not shrink the object or widen the target to make it fit.
- "inside": for a round container, half the diagonal of the object's length and width must be at most half_m minus {FIT_CLEARANCE_M}; for a square one, the object's footprint must fit inside half_m minus {FIT_CLEARANCE_M} on both axes at its yaw.
- A long thin object does not fit a cup or mug lying down. Stand it on end: make its long dimension the height, so its footprint is small.
- "on top of": the object's narrower side must be no wider than the target.
- The width (second number of size_m) must be at most {GRIPPER_MAX_WIDTH_M}.
- At the start the object's footprint must be at least 0.02 clear of the target's: keep the two centres far apart, for example y = -0.2 for the object and y = 0.15 for the target.
- shape is always "box". The kind is "container" for inside and "surface" for on top of."""


def build_fewshot_messages(text, contract, examples):
    """The chat for the few-shot baseline: the checker's rules spelled out, and verified training examples as earlier
    turns. `examples` are rows of a *_verified.jsonl file."""
    messages = []
    for example in examples:
        messages.append({"role": "user", "content": build_prompt(example["text"], example["contract"]) + CHECKER_RULES})
        messages.append({"role": "assistant", "content": json.dumps(example["spec"])})
    messages.append({"role": "user", "content": build_prompt(text, contract) + CHECKER_RULES})
    return messages
