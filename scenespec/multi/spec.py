"""Scene spec v1 and its stage 1: 2 to 4 named box objects, one target as in v0, and the names of the one or two
objects that go to the target. The other objects are clutter and stay where they are. Standard library only.
"""
import json
from dataclasses import dataclass

from scenespec.spec import FOOTPRINTS, KINDS, SHAPES, SIZE_M, TARGET_HALF_M, TARGET_HEIGHT_M, X_M, Y_M, YAW_RAD, SpecError, TargetSpec, _choice, _keys, _number, _numbers, _reject_constant, _unique_keys

SPEC_VERSION = 1
OBJECTS = (2, 4)
TASK_OBJECTS = (1, 2)
NAME_CHARS = 60


@dataclass(frozen=True)
class NamedObject:
    name: str
    shape: str
    size_m: tuple
    xy_m: tuple
    yaw_rad: float


@dataclass(frozen=True)
class SceneSpecV1:
    objects: tuple
    target: TargetSpec
    task_objects: tuple

    def by_name(self, name):
        return next(o for o in self.objects if o.name == name)


def _name(value, where):
    if not isinstance(value, str) or not value.strip() or len(value) > NAME_CHARS:
        raise SpecError("bad_name", where)
    return value


def parse_spec(text):
    """The SceneSpecV1 a model output holds, or SpecError. The output must be one JSON object and nothing else."""
    if not isinstance(text, str):
        raise SpecError("not_text")
    try:
        raw = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as error:
        raise SpecError("not_json", str(error)) from error
    _keys(raw, ("version", "objects", "target", "task_objects"), "spec")
    if isinstance(raw["version"], bool) or raw["version"] != SPEC_VERSION:
        raise SpecError("wrong_version", repr(raw["version"]))
    if not isinstance(raw["objects"], list) or not OBJECTS[0] <= len(raw["objects"]) <= OBJECTS[1]:
        raise SpecError("wrong_length", f"objects needs {OBJECTS[0]} to {OBJECTS[1]} entries")
    objects = []
    for k, o in enumerate(raw["objects"]):
        where = f"objects[{k}]"
        _keys(o, ("name", "shape", "size_m", "xy_m", "yaw_rad"), where)
        objects.append(NamedObject(name=_name(o["name"], where + ".name"), shape=_choice(o["shape"], SHAPES, where + ".shape"), size_m=_numbers(o["size_m"], (SIZE_M,) * 3, where + ".size_m"),
                                   xy_m=_numbers(o["xy_m"], (X_M, Y_M), where + ".xy_m"), yaw_rad=_number(o["yaw_rad"], YAW_RAD, where + ".yaw_rad")))
    names = [o.name for o in objects]
    if len(set(names)) != len(names):
        raise SpecError("duplicate_name", str(names))
    task = raw["task_objects"]
    if not isinstance(task, list) or not TASK_OBJECTS[0] <= len(task) <= TASK_OBJECTS[1]:
        raise SpecError("wrong_length", f"task_objects needs {TASK_OBJECTS[0]} to {TASK_OBJECTS[1]} names")
    if any(not isinstance(n, str) or n not in names for n in task) or len(set(task)) != len(task):
        raise SpecError("unknown_task_object", str(task))
    t = raw["target"]
    _keys(t, ("kind", "footprint", "half_m", "height_m", "xy_m"), "target")
    target = TargetSpec(kind=_choice(t["kind"], KINDS, "target.kind"), footprint=_choice(t["footprint"], FOOTPRINTS, "target.footprint"), half_m=_number(t["half_m"], TARGET_HALF_M, "target.half_m"),
                        height_m=_number(t["height_m"], TARGET_HEIGHT_M, "target.height_m"), xy_m=_numbers(t["xy_m"], (X_M, Y_M), "target.xy_m"))
    return SceneSpecV1(objects=tuple(objects), target=target, task_objects=tuple(task))


def dump_spec(spec):
    """The canonical JSON text of a v1 spec: what a model is trained to write."""
    t = spec.target
    return json.dumps({"version": SPEC_VERSION,
                       "objects": [{"name": o.name, "shape": o.shape, "size_m": [round(v, 4) for v in o.size_m], "xy_m": [round(v, 3) for v in o.xy_m], "yaw_rad": round(o.yaw_rad, 3)} for o in spec.objects],
                       "target": {"kind": t.kind, "footprint": t.footprint, "half_m": round(t.half_m, 4), "height_m": round(t.height_m, 4), "xy_m": [round(v, 3) for v in t.xy_m]},
                       "task_objects": list(spec.task_objects)})
