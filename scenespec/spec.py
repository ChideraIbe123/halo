"""Scene spec v0 and checker stage 1: strict JSON, known keys, finite numbers, values within bounds.

Standard library only. Lengths are metres, angles radians, positions are in the robot base frame on the table.
The task contract (which object, which target, which relation) is NOT part of the spec.
"""
import json
import math
from dataclasses import dataclass

SPEC_VERSION = 0
SHAPES = ("box",)
KINDS = ("container", "surface")
FOOTPRINTS = ("square", "round")
SIZE_M = (0.005, 0.30)                  # each full extent of the object: length, width, height
X_M = (0.30, 0.70)
Y_M = (-0.30, 0.30)
YAW_RAD = (-math.pi / 2, math.pi / 2)
TARGET_HALF_M = (0.03, 0.15)            # half-width or radius; inner, for a container
TARGET_HEIGHT_M = (0.005, 0.30)         # wall height of a container, thickness of a surface


class SpecError(ValueError):
    """Stage 1 failure. `reason` is a short stable code; the message adds the detail."""

    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class ObjectSpec:
    shape: str
    size_m: tuple
    xy_m: tuple
    yaw_rad: float


@dataclass(frozen=True)
class TargetSpec:
    kind: str
    footprint: str
    half_m: float
    height_m: float
    xy_m: tuple


@dataclass(frozen=True)
class SceneSpec:
    object: ObjectSpec
    target: TargetSpec


def _reject_constant(name):
    raise SpecError("non_finite_number", name)


def _unique_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise SpecError("duplicate_key", str(keys))
    return dict(pairs)


def _keys(value, expected, where):
    if not isinstance(value, dict):
        raise SpecError("not_an_object", where)
    if set(value) != set(expected):
        raise SpecError("wrong_keys", f"{where}: missing {sorted(set(expected) - set(value))}, unknown {sorted(set(value) - set(expected))}")


def _number(value, bounds, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError("not_a_number", where)
    if not math.isfinite(value):
        raise SpecError("non_finite_number", where)
    if not bounds[0] <= value <= bounds[1]:
        raise SpecError("out_of_bounds", f"{where}={value} not in [{bounds[0]}, {bounds[1]}]")
    return float(value)


def _numbers(value, bounds, where):
    if not isinstance(value, list) or len(value) != len(bounds):
        raise SpecError("wrong_length", f"{where} needs {len(bounds)} numbers")
    return tuple(_number(v, b, f"{where}[{k}]") for k, (v, b) in enumerate(zip(value, bounds)))


def _choice(value, choices, where):
    if not isinstance(value, str) or value not in choices:
        raise SpecError("unknown_value", f"{where}={value!r} not in {list(choices)}")
    return value


def parse_spec(text):
    """The SceneSpec a model output holds, or SpecError. The output must be one JSON object and nothing else."""
    if not isinstance(text, str):
        raise SpecError("not_text")
    try:
        raw = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as error:
        raise SpecError("not_json", str(error)) from error
    _keys(raw, ("version", "object", "target"), "spec")
    if isinstance(raw["version"], bool) or raw["version"] != SPEC_VERSION:
        raise SpecError("wrong_version", repr(raw["version"]))
    o, t = raw["object"], raw["target"]
    _keys(o, ("shape", "size_m", "xy_m", "yaw_rad"), "object")
    _keys(t, ("kind", "footprint", "half_m", "height_m", "xy_m"), "target")
    return SceneSpec(
        object=ObjectSpec(shape=_choice(o["shape"], SHAPES, "object.shape"), size_m=_numbers(o["size_m"], (SIZE_M,) * 3, "object.size_m"),
                          xy_m=_numbers(o["xy_m"], (X_M, Y_M), "object.xy_m"), yaw_rad=_number(o["yaw_rad"], YAW_RAD, "object.yaw_rad")),
        target=TargetSpec(kind=_choice(t["kind"], KINDS, "target.kind"), footprint=_choice(t["footprint"], FOOTPRINTS, "target.footprint"),
                          half_m=_number(t["half_m"], TARGET_HALF_M, "target.half_m"), height_m=_number(t["height_m"], TARGET_HEIGHT_M, "target.height_m"),
                          xy_m=_numbers(t["xy_m"], (X_M, Y_M), "target.xy_m")),
    )


def dump_spec(spec):
    """The canonical JSON text of a spec: what a model is trained to write."""
    o, t = spec.object, spec.target
    return json.dumps({"version": SPEC_VERSION,
                       "object": {"shape": o.shape, "size_m": [round(v, 4) for v in o.size_m], "xy_m": [round(v, 3) for v in o.xy_m], "yaw_rad": round(o.yaw_rad, 3)},
                       "target": {"kind": t.kind, "footprint": t.footprint, "half_m": round(t.half_m, 4), "height_m": round(t.height_m, 4), "xy_m": [round(v, 3) for v in t.xy_m]}})
