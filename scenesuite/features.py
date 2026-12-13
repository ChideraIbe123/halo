"""The scene quantities a policy reads at the start, by name: the axes the weak-region search looks along."""

import json
import math

FEATURES = {
    "object height (cm)": lambda s: 100 * s["H"],
    "gripped width (cm)": lambda s: 100 * s["W"],
    "object length (cm)": lambda s: 100 * s["L"],
    "object x, away from the robot (cm)": lambda s: 100 * s["ox"],
    "object y, to the robot's left (cm)": lambda s: 100 * s["oy"],
    "target x (cm)": lambda s: 100 * s["tx"],
    "target y (cm)": lambda s: 100 * s["ty"],
    "object turned from straight (deg)": lambda s: abs(s["yaw_deg"]),
    "target half-width (cm)": lambda s: 100 * s["target_half"],
    "target height (cm)": lambda s: 100 * s["target_height"],
    "carry distance (cm)": lambda s: 100 * math.hypot(s["tx"] - s["ox"], s["ty"] - s["oy"]),
    "object distance from the robot base (cm)": lambda s: 100 * math.hypot(s["ox"], s["oy"]),
    "target distance from the robot base (cm)": lambda s: 100 * math.hypot(s["tx"], s["ty"]),
}


def from_spec(text):
    """The scene record the features read, from a spec's JSON text."""
    s = json.loads(text)
    (length, width, height), (ox, oy), (tx, ty) = s["object"]["size_m"], s["object"]["xy_m"], s["target"]["xy_m"]
    return dict(
        ox=ox,
        oy=oy,
        tx=tx,
        ty=ty,
        L=length,
        W=width,
        H=height,
        yaw_deg=math.degrees(s["object"]["yaw_rad"]),
        target_half=s["target"]["half_m"],
        target_height=s["target"]["height_m"],
    )


def feature_values(text):
    scene = from_spec(text)
    return {name: round(fn(scene), 3) for name, fn in FEATURES.items()}
