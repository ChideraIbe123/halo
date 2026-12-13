"""The measure evaluator runs arithmetic over scene quantities and nothing else."""

import math

import pytest

from scenesuite.quantities import CONST, ExprError, compile_expr, quantities

SCENE = {
    "object": {"size_m": [0.12, 0.02, 0.015], "xy_m": [0.45, -0.1], "yaw_rad": 0.0},
    "target": {"kind": "container", "footprint": "round", "xy_m": [0.6, 0.15], "half_m": 0.07, "height_m": 0.08},
}


def test_quantities_follow_the_scene():
    q = quantities(SCENE)
    assert q["carry_distance"] == pytest.approx(math.hypot(0.15, 0.25))
    assert q["object_reach"] == pytest.approx(math.hypot(0.12, 0.02) / 2)
    assert q["grasp_slack"] == pytest.approx(CONST["gripper_open"] - 0.02)
    assert q["start_gap"] == pytest.approx(q["carry_distance"] - q["object_reach"] - (0.07 + CONST["wall"]))
    assert q["fit_margin"] == pytest.approx(0.07 - CONST["clearance"] - q["object_reach"])


def test_expression_is_evaluated_and_names_reported():
    fn, used = compile_expr("max(object_base_distance, target_base_distance) - hypot(ox, oy)")
    q = quantities(SCENE)
    assert fn(q) == pytest.approx(max(q["object_base_distance"], q["target_base_distance"]) - math.hypot(0.45, -0.1))
    assert used == ["object_base_distance", "ox", "oy", "target_base_distance"]


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('true')",
        "ox.real",
        "open('x')",
        "ox if oy else tx",
        "ox < oy",
        "[ox][0]",
        "unknown_name + 1",
        "min(*[ox, oy])",
        "max(ox, key=abs)",
        "'text'",
        "",
        "1 + " * 200 + "1",
    ],
)
def test_anything_but_arithmetic_is_rejected(text):
    with pytest.raises(ExprError):
        compile_expr(text)


def test_a_value_that_is_not_a_finite_number_raises():
    fn, _ = compile_expr("1 / (ox - ox)")
    with pytest.raises(ArithmeticError):
        fn(quantities(SCENE))
    fn, _ = compile_expr("(0 - 1) ** 0.5")
    with pytest.raises(ArithmeticError):
        fn(quantities(SCENE))
