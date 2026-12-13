"""The plan validator accepts the saved plans and names what is wrong with a broken one."""

import copy

import pytest

from scenesuite import plan, runs
from scenesuite.settings import STANDARD

KEYS = ("marker_in_mug", "spoon_on_plate")


@pytest.fixture(scope="module", params=KEYS)
def saved(request):
    return runs.read_json(runs.run_dir(request.param) / runs.PLAN)


def errors_of(saved, change):
    broken = copy.deepcopy(saved["plan"])
    change(broken)
    return plan.validate(broken, offered=saved["offered_objects"], original=saved["task"]["contract"]["object_name"])[
        0
    ]


def factor(p, sets):
    return next(f for f in p["factors"] if f.get("sets") == sets)


def test_saved_plans_are_accepted_with_their_context(saved):
    errors, _, _ = plan.validate(
        saved["plan"],
        offered=saved["offered_objects"],
        original=saved["task"]["contract"]["object_name"],
        context=plan.saved_context(saved),
    )
    assert errors == []


def test_unknown_setting_is_named(saved):
    errors = errors_of(saved, lambda p: factor(p, "obs_noise_m").update(sets="camera_blur"))
    assert any("unknown setting" in e and "camera_blur" in e for e in errors)


def test_default_level_of_a_scale_must_hold_the_normal_value(saved):
    def change(p):
        f = factor(p, "friction_finger_scale")
        f["levels"][f["default_level"]].update(low=0.5, high=0.8)

    assert any("must contain its normal value 1.0" in e for e in errors_of(saved, change))


def test_a_setting_may_have_one_factor_only(saved):
    errors = errors_of(
        saved, lambda p: p["factors"].append(dict(copy.deepcopy(factor(p, "obs_noise_m")), name="second_noise"))
    )
    assert any("already set by factor" in e for e in errors)


def test_object_names_must_come_from_the_offered_list(saved):
    def change(p):
        f = factor(p, "object_variant")
        f["levels"][-1]["objects"].append("grand piano")

    assert any("grand piano" in e and "not in the list of objects given" in e for e in errors_of(saved, change))


def test_a_family_left_out_must_be_explained(saved):
    def change(p):
        p["factors"] = [f for f in p["factors"] if f["family"] != "changes_mid_task"]
        p["not_applicable"] = []

    assert any("changes_mid_task" in e for e in errors_of(saved, change))


def test_a_measure_must_be_arithmetic(saved):
    errors = errors_of(
        saved, lambda p: next(f for f in p["factors"] if f.get("measure")).update(measure="__import__('os')")
    )
    assert any("rejected" in e for e in errors)


def test_suite_plan_puts_the_standard_conditions_first_and_keeps_the_planner_factors(saved):
    suite_plan = plan.standard_plan(saved)
    standard = [f for f in suite_plan["factors"] if f["source"] == "standard"]
    assert [f["sets"] for f in standard] == list(STANDARD)
    assert suite_plan["factors"][: len(standard)] == standard
    assert all(f["levels"][0]["label"] == "normal" and f["default_level"] == 0 for f in standard)
    own = {
        f["name"] for f in saved["plan"]["factors"] if not (isinstance(f.get("sets"), str) and f["sets"] in STANDARD)
    }
    assert {f["name"] for f in suite_plan["factors"] if f["source"] == "planner"} == own
    pool = factor(suite_plan, "object_variant")["levels"][-1]
    grouped = {o for level in factor(saved["plan"], "object_variant")["levels"] for o in level["objects"]}
    assert pool["random_pool"] and set(pool["objects"]) == set(saved["offered_objects"]) - grouped


def test_prompt_states_the_task_and_carries_findings_only_when_given(saved):
    ctx = plan.saved_context(saved)
    args = (saved["task"]["text"], ctx["base"], ctx["contract"], ctx["sizes"], ctx["library"], ctx["offered"])
    plain, follow_up = plan.prompt(*args), plan.prompt(*args, findings="fails when the object is under 2 cm tall")
    assert saved["task"]["text"] in plain and "earlier round" not in plain and "{" + "findings" + "}" not in plain
    assert "fails when the object is under 2 cm tall" in follow_up and "earlier round" in follow_up


def test_a_follow_up_plan_keeps_its_own_levels_for_a_standard_condition(saved):
    first = plan.standard_plan(saved)
    again = plan.standard_plan(dict(saved, planner=dict(findings="- reading_jitter: success drops from 3 cm")))
    written = factor(saved["plan"], "obs_noise_m")
    assert (
        factor(first, "obs_noise_m")["source"] == "standard"
        and factor(first, "obs_noise_m")["levels"][1]["label"] == "0.25 cm"
    )
    assert factor(again, "obs_noise_m")["source"] == "planner" and [
        lv["label"] for lv in factor(again, "obs_noise_m")["levels"]
    ] == [lv["label"] for lv in written["levels"]]
    assert sum(f["source"] == "standard" for f in again["factors"]) == sum(
        setting not in {f.get("sets") for f in saved["plan"]["factors"] if isinstance(f.get("sets"), str)}
        for setting in STANDARD
    )


def test_a_knock_written_with_its_direction_is_still_the_standard_knock(saved):
    written = copy.deepcopy(saved)
    knock = factor(written["plan"], "nudge_slide_m")
    knock.update(
        sets=["nudge_slide_m", "nudge_deg"],
        levels=[
            dict(label=lv["label"], ranges=dict(nudge_slide_m=[lv["low"], lv["high"]], nudge_deg=[0, 90]))
            for lv in knock["levels"]
        ],
    )
    assert plan.standard_setting(knock) == "nudge_slide_m" and plan.compound_errors(written["plan"]) == []
    suite_plan = plan.standard_plan(written)
    setters = [
        f["name"]
        for f in suite_plan["factors"]
        if "nudge_slide_m" in ([f["sets"]] if isinstance(f.get("sets"), str) else (f.get("sets") or []))
    ]
    assert setters == ["knock"] and factor(suite_plan, "nudge_slide_m")["planner_name"] == knock["name"]
    assert (
        plan.validate(
            suite_plan,
            offered=saved["offered_objects"],
            original=saved["task"]["contract"]["object_name"],
            max_levels=plan.SUITE_MAX_LEVELS,
        )[0]
        == []
    )


def test_two_simulator_settings_in_one_factor_are_sent_back(saved):
    written = copy.deepcopy(saved["plan"])
    noise = factor(written, "obs_noise_m")
    noise.update(
        sets=["obs_noise_m", "obs_dropout"],
        levels=[
            dict(label=lv["label"], ranges=dict(obs_noise_m=[lv["low"], lv["high"]], obs_dropout=[0, 0]))
            for lv in noise["levels"]
        ],
    )
    errors = plan.compound_errors(written)
    assert len(errors) == 1 and noise["name"] in errors[0] and "its own factor" in errors[0]
    assert (
        plan.standard_setting(noise) is None
        and plan.standard_setting(factor(written, "friction_table_scale")) == "friction_table_scale"
    )
