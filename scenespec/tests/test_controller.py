"""Stage 4: the fixed controller solves hand-written scenes that should work and fails ones that cannot.

Needs mujoco and the Menagerie robot models (SCENESPEC_MENAGERIE); skipped without them.
"""
import json
import os
from pathlib import Path

import pytest

MENAGERIE = os.environ.get("SCENESPEC_MENAGERIE")
pytestmark = pytest.mark.skipif(not MENAGERIE or not (Path(MENAGERIE) / "robotiq_2f85").exists(), reason="needs mujoco and SCENESPEC_MENAGERIE")
SCENES = json.loads((Path(__file__).parents[1] / "data" / "controller_scenes_v0.json").read_text())["scenes"]
REQUIRED_PASSES = 18


def run(scene):
    pytest.importorskip("mujoco")
    from scenespec.controller import check_controller      # noqa: PLC0415 - mujoco is absent on the official eval path
    from scenespec.spec import parse_spec      # noqa: PLC0415

    spec = parse_spec(json.dumps({"version": 0, "object": {"shape": "box", "size_m": scene["size_m"], "xy_m": scene["xy_m"], "yaw_rad": scene["yaw_rad"]},
                                  "target": {"kind": scene["kind"], "footprint": scene["footprint"], "half_m": scene["half_m"], "height_m": scene["height_m"], "xy_m": scene["target_xy_m"]}}))
    return check_controller(spec, scene["relation"], Path(MENAGERIE))


def test_controller_solves_the_hand_written_scenes():
    passed = [scene["name"] for scene in SCENES if all(run(scene)[0].values())]
    assert len(passed) >= REQUIRED_PASSES, f"only {len(passed)} of {len(SCENES)} pass: failing {sorted({s['name'] for s in SCENES} - set(passed))}"


@pytest.mark.parametrize("change, failed_check", [
    ({"size_m": [0.12, 0.075, 0.12], "half_m": 0.04, "footprint": "round"}, "goal_reached"),          # far too big for the container
    ({"size_m": [0.14, 0.03, 0.03], "yaw_rad": 0.0, "half_m": 0.035, "height_m": 0.10}, "goal_reached"),   # a marker held flat cannot enter a 7 cm cup
])
def test_controller_fails_scenes_that_cannot_work(change, failed_check):
    scene = {**SCENES[0], **change}
    checks, measured = run(scene)
    assert checks.get(failed_check) is False or checks.get("path_reachable") is False, (checks, measured)
