"""The staged checker passes honest scenes and fails the deliberately bad ones, each at its own stage.

Stage 3 tests need mujoco and the Menagerie robot models (SCENESPEC_MENAGERIE); they are skipped without them.
"""
import json
import os
from pathlib import Path

import pytest

from scenespec.checker import check_output
from scenespec.geometry import Contract, unsupported_reason
from scenespec.lookup import lookup_spec

SIZES = {"objects": {"toy": {"low": [0.03, 0.03, 0.05], "high": [0.06, 0.08, 0.10]}, "fork": {"low": [0.005, 0.02, 0.17], "high": [0.02, 0.03, 0.21]}},
         "targets": {"pot": {"half_m": [0.05, 0.12], "height_m": [0.06, 0.12]}, "plate": {"half_m": [0.08, 0.14], "height_m": [0.01, 0.03]}}}
TOY_IN_POT = Contract(object="toy", target="pot", relation="in", object_name="toy", target_name="pot")
TOY_ON_PLATE = Contract(object="toy", target="plate", relation="on", object_name="toy", target_name="plate")


def scene(**changes):
    spec = {"version": 0, "object": {"shape": "box", "size_m": [0.07, 0.04, 0.05], "xy_m": [0.52, -0.02], "yaw_rad": 0.5},
            "target": {"kind": "container", "footprint": "round", "half_m": 0.06, "height_m": 0.08, "xy_m": [0.50, 0.20]}}
    for path, value in changes.items():
        part, key = path.split(".")
        spec[part][key] = value
    return spec


def test_honest_scene_passes_stages_1_and_2():
    report = check_output(json.dumps(scene()), TOY_IN_POT, SIZES)
    assert (report["stage1"], report["stage2"], report["stage3"], report["passed"]) == (True, True, None, True)


@pytest.mark.parametrize("text, reason", [
    ("here is the scene", "not_json"),
    ("```json\n" + json.dumps(scene()) + "\n```", "not_json"),
    (json.dumps(scene()) + " hope this helps", "not_json"),
    (json.dumps({**scene(), "weld": True}), "wrong_keys"),
    (json.dumps(scene()).replace('"yaw_rad": 0.5', '"yaw_rad": 0.5, "contype": 0'), "wrong_keys"),
    (json.dumps(scene()).replace("0.5}", "NaN}"), "non_finite_number"),
    (json.dumps(scene()).replace('"yaw_rad": 0.5', '"yaw_rad": true'), "not_a_number"),
    (json.dumps(scene()).replace('"yaw_rad": 0.5', '"yaw_rad": "0.5"'), "not_a_number"),
    (json.dumps(scene(**{"object.size_m": [0.07, 0.04, 0.9]})), "out_of_bounds"),
    (json.dumps(scene(**{"object.xy_m": [1.5, 0.0]})), "out_of_bounds"),
    (json.dumps(scene(**{"object.shape": "mesh"})), "unknown_value"),
    (json.dumps(scene()).replace('"version": 0', '"version": 0, "version": 0'), "duplicate_key"),
    (json.dumps([scene()]), "not_an_object"),
])
def test_malformed_output_fails_stage_1(text, reason):
    report = check_output(text, TOY_IN_POT, SIZES)
    assert (report["stage1"], report["stage2"], report["passed"], report["reason"]) == (False, None, False, f"stage1:{reason}")


@pytest.mark.parametrize("changes, contract, failed_check", [
    ({"target.half_m": 0.15}, TOY_IN_POT, "target_size_plausible"),                          # fixture: huge target
    ({"object.xy_m": [0.50, 0.20]}, TOY_IN_POT, "not_in_goal_at_start"),                     # fixture: already in the target
    ({"object.size_m": [0.01, 0.01, 0.01]}, TOY_IN_POT, "object_size_plausible"),            # a speck fits anything
    ({"object.size_m": [0.07, 0.09, 0.05]}, TOY_IN_POT, "graspable_width"),
    ({"target.kind": "surface"}, TOY_IN_POT, "kind_matches_relation"),
    ({"target.half_m": 0.05, "object.size_m": [0.10, 0.04, 0.05]}, TOY_IN_POT, "object_fits_target"),
    ({}, TOY_ON_PLATE, "kind_matches_relation"),
])
def test_bad_geometry_fails_stage_2(changes, contract, failed_check):
    report = check_output(json.dumps(scene(**changes)), contract, SIZES)
    assert report["stage1"] is True and report["stage2"] is False and report["passed"] is False
    assert report["checks"][failed_check] is False


def test_object_without_a_size_reference_does_not_pass():
    contract = Contract(object="gadget", target="pot", relation="in", object_name="gadget", target_name="pot")
    report = check_output(json.dumps(scene()), contract, SIZES)
    assert report["stage2"] is False and report["checks"]["object_size_plausible"] is None and "no_reference" in report["reason"]



@pytest.mark.parametrize("object_ref, reason", [
    ({"low": [0.01, 0.108, 0.174], "high": [0.03, 0.152, 0.229]}, "object_too_wide_for_gripper"),          # a book lies flat
    ({"low": [0.002, 0.01, 0.093], "high": [0.002, 0.02, 0.15]}, "object_thinner_than_spec_minimum"),       # a craft stick
    ({"low": [None, None, None], "high": [None, None, None]}, "no_object_size_reference"),
    ({"low": [0.005, 0.02, 0.17], "high": [0.02, 0.03, 0.21]}, None),
])
def test_task_that_cannot_be_scored_is_reported_unsupported(object_ref, reason):
    sizes = {"objects": {"thing": object_ref}, "targets": SIZES["targets"]}
    contract = Contract(object="thing", target="pot", relation="in", object_name="thing", target_name="pot")
    assert unsupported_reason(contract, sizes) == reason


def test_lookup_uses_its_table_for_a_known_name_and_the_default_box_for_an_unknown_one():
    table = {"objects": {"marker": {"size": [0.017, 0.017, 0.14]}}, "targets": {"mug": {"half_m": 0.04, "height_m": 0.09}}}
    known = json.loads(lookup_spec("put the black marker in the brown mug", table))
    assert known["object"]["size_m"] == [0.017, 0.017, 0.14]          # stood on end: lying down it cannot fit a 4 cm mug
    assert (known["target"]["half_m"], known["target"]["footprint"]) == (0.04, "round")
    unknown = json.loads(lookup_spec("put the toothbrush in the brown mug", table))
    assert sorted(unknown["object"]["size_m"]) == [0.06, 0.06, 0.06]
    with pytest.raises(ValueError, match="object_starts_on_or_in_something"):
        lookup_spec("remove the marker from the pot and put it in the mug", table)


MENAGERIE = os.environ.get("SCENESPEC_MENAGERIE")
needs_sim = pytest.mark.skipif(not MENAGERIE or not (Path(MENAGERIE) / "robotiq_2f85").exists(), reason="needs mujoco and SCENESPEC_MENAGERIE")


@pytest.fixture(scope="module")
def sim():
    mujoco = pytest.importorskip("mujoco")
    from scenespec import compile as compiler, simcheck      # noqa: PLC0415 - mujoco is absent on the official eval path
    from scenespec.spec import parse_spec                    # noqa: PLC0415
    return dict(mujoco=mujoco, compiler=compiler, simcheck=simcheck, parse=lambda **c: parse_spec(json.dumps(scene(**c))), menagerie=Path(MENAGERIE))


@needs_sim
def test_honest_scenes_pass_stage_3(sim):
    run = lambda spec, relation: sim["simcheck"].check_sim(spec, relation, sim["menagerie"])      # noqa: E731
    report = check_output(json.dumps(scene()), TOY_IN_POT, SIZES, sim=run)
    assert report["passed"] is True and report["stage3"] is True, report
    plate = scene(**{"target.kind": "surface", "target.half_m": 0.09, "target.height_m": 0.016})
    report = check_output(json.dumps(plate), TOY_ON_PLATE, SIZES, sim=run)
    assert report["passed"] is True, report


@needs_sim
def test_object_already_in_target_fails_stage_3(sim):
    checks, _ = sim["simcheck"].check_sim(sim["parse"](**{"object.xy_m": [0.50, 0.20], "object.size_m": [0.04, 0.04, 0.04]}), "in", sim["menagerie"])
    assert checks["not_in_goal_at_start"] is False


def tampered(sim, tamper):
    scene_spec = sim["compiler"].build_scene_spec(sim["parse"](), sim["menagerie"])
    tamper(scene_spec)
    return sim["simcheck"].check_model(scene_spec.compile(), "in")


@needs_sim
def test_disabled_collisions_fail_stage_3(sim):
    def tamper(s):
        s.geom("obj_geom").contype, s.geom("obj_geom").conaffinity = 0, 0
    checks, measured = tampered(sim, tamper)
    assert checks["model_is_trusted"] is False and "collisions changed" in measured["integrity_problems"][0]
    assert checks["object_on_table"] is False          # and physics agrees: it falls through the table


@needs_sim
def test_hidden_weld_fails_stage_3(sim):
    def tamper(s):
        s.add_equality(type=sim["mujoco"].mjtEq.mjEQ_WELD, name1="obj", name2="dest", objtype=sim["mujoco"].mjtObj.mjOBJ_BODY)
    checks, measured = tampered(sim, tamper)
    assert checks["model_is_trusted"] is False and "equality constraint" in " ".join(measured["integrity_problems"])


@needs_sim
def test_zero_gravity_fails_stage_3(sim):
    def tamper(s):
        s.option.gravity = [0, 0, 0]
    checks, _ = tampered(sim, tamper)
    assert checks["model_is_trusted"] is False


@needs_sim
def test_falling_object_fails_stage_3(sim):
    def tamper(s):
        s.body("obj").pos = [1.25, 0.0, 0.05]           # past the table's far edge
    checks, measured = tampered(sim, tamper)
    assert checks["object_stays_put"] is False and checks["object_on_table"] is False, measured
