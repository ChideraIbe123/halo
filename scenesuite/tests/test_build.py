"""A suite rebuilds to the same scenes, every scene passes the team's checker, and a case changes only what it says."""

import copy
import json

import pytest
from scenespec.geometry import Contract, check_geometry
from scenespec.spec import parse_spec

from scenesuite import build, report, runs
from scenesuite.settings import SIM
from scenesuite.tasks import load_sizes

KEYS = ("marker_in_mug", "spoon_on_plate")
SMALL = build.scaled(0.25)


@pytest.fixture(scope="module", params=KEYS)
def suite(request):
    saved = runs.read_json(runs.run_dir(request.param) / runs.PLAN)
    return (request.param, saved, *build.build_suite(saved, request.param, size=SMALL))


def test_the_example_suites_rebuild_to_their_recorded_scenes():
    for key in KEYS:
        report.rebuilt(key)  # raises when the rebuilt suite's fingerprint differs from build.json


def test_another_seed_gives_other_scenes_and_the_same_seed_the_same(suite):
    key, saved, _, records, _ = suite
    assert build.build_suite(saved, key, size=SMALL)[1] == records
    assert build.build_suite(saved, key, seed=build.SEED + 1, size=SMALL)[1] != records


def test_every_built_scene_passes_the_layout_checks(suite):
    key, saved, _, records, scenes = suite
    relation = saved["task"]["contract"]["relation"]
    built = [r for r in records if r["status"] == "built"]
    assert len(built) == len(scenes) > 500
    for r in built:
        geo = check_geometry(
            parse_spec(r["spec"]),
            Contract("object", "target", relation, "object", "target"),
            {"objects": {}, "targets": {}},
        )
        assert all(v is True for k, v in geo.items() if "size_plausible" not in k), (r["case_id"], geo)


def test_a_case_with_one_thing_changed_changes_only_that(suite):
    _, _, suite_plan, records, _ = suite
    factors = {f["name"]: f for f in suite_plan["factors"]}
    paired = {name: set(SIM[name].get("pair", ())) for name in SIM}
    for r in records:
        if r["status"] != "built":
            continue
        written = set(r["sim"]) - {"seed"}
        if r["mode"] == "default":
            assert not written and not r["object_variant"]
            continue
        varied = [factors[name] for name in (r["pair"] if r["mode"] == "pair" else [r["varied"]])]
        allowed = set()
        for f in varied:
            if isinstance(f.get("sets"), str) and f["sets"] in SIM:
                allowed |= {f["sets"]} | paired[f["sets"]]
        assert written <= allowed, (r["case_id"], written, allowed)
        off_default = {name for name, f in factors.items() if r["levels"][name] != f["default_level"]}
        assert off_default == {f["name"] for f in varied}


def test_levels_are_met_and_sizes_stay_real(suite):
    _, saved, suite_plan, records, _ = suite
    sizes, original = load_sizes(), saved["task"]["contract"]["object_name"]
    low, high = sizes["objects"][original]["low"], sizes["objects"][original]["high"]
    for r in records:
        if r["status"] != "built":
            continue
        for f in suite_plan["factors"]:
            level = f["levels"][r["levels"][f["name"]]]
            if f.get("measure"):
                assert level["low"] <= r["measured"][f["name"]] <= level["high"]
            elif isinstance(f.get("sets"), str) and f["sets"] in SIM and r["levels"][f["name"]] != f["default_level"]:
                assert level["low"] <= r["sim"][f["sets"]] <= level["high"]
        if not r["object_variant"]:
            extents = sorted(json.loads(r["spec"])["object"]["size_m"])
            assert all(
                (lo is None or v >= lo - 1e-9) and (hi is None or v <= hi + 1e-9)
                for v, lo, hi in zip(extents, low, high, strict=True)
            ), (r["case_id"], extents)


def test_summary_counts_what_was_built(suite):
    _, _, suite_plan, records, scenes = suite
    s = build.summary(suite_plan, records, SMALL)
    assert s["built"] == len(scenes) == sum(s["built_by_kind"].values())
    assert s["built_by_kind"]["default"] == SMALL["default_pool"] and s["built_by_kind"]["pair"] <= SMALL["pairs"]
    assert s["random_pool"]["scenes"] <= SMALL["pool"] and s["random_pool"]["objects"] > 20


def test_a_scene_on_the_edge_of_its_real_size_range_still_builds_unchanged():
    # the tray of this task is exactly as low as its reviewed range allows; a multiplier of 1 must not be clipped away
    saved = runs.read_json(runs.run_dir("block_on_tray_0100") / runs.PLAN)
    sizes = load_sizes()
    assert saved["base_scene"]["target"]["height_m"] == sizes["targets"]["tray"]["height_m"][0]
    _, records, _ = build.build_suite(saved, "block_on_tray_0100", size=SMALL)
    assert sum(r["status"] == "built" and r["mode"] == "default" for r in records) == SMALL["default_pool"]
    assert build.trial_errors(saved) == []


def test_a_plan_that_cannot_be_built_is_sent_back_with_the_reason():
    saved = copy.deepcopy(runs.read_json(runs.run_dir("block_on_tray_0100") / runs.PLAN))
    factor = next(f for f in saved["plan"]["factors"] if f.get("sets") == "target_height_scale")
    factor["levels"][-1].update(label="far beyond any tray", low=3.6, high=4.0)
    errors = build.trial_errors(saved)
    assert (
        len(errors) == 1
        and factor["name"] in errors[0]
        and "far beyond any tray" in errors[0]
        and "outside_real_size_range" in errors[0]
    )


def test_a_stance_that_scaling_would_undo_is_not_built():
    assert (
        build.stance_kept([0.06, 0.05, 0.04], "flat")
        and build.stance_kept([0.04, 0.05, 0.06], "on_end")
        and build.stance_kept([0.05, 0.06, 0.04], "as_written")
    )
    assert not build.stance_kept([0.0469, 0.05, 0.05], "flat") and not build.stance_kept([0.05, 0.05, 0.042], "on_end")
    # this follow-up plan pairs a stance factor with a length factor: the pairs that shorten the object out of its stance are redrawn
    saved = runs.read_json(runs.run_dir("toy_in_bowl_0011_followup") / runs.PLAN)
    _, records, _ = build.build_suite(saved, "toy_in_bowl_0011_followup")
    built = [r for r in records if r["status"] == "built"]
    assert len(built) > 3000 and all(
        build.stance_kept(json.loads(r["spec"])["object"]["size_m"], r["stance"]) for r in built
    )
