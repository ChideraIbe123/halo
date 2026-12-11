"""Tasks come from the team's development set or from a file of one's own, and both feed the same pipeline."""

import json

from scenesuite import build, plan, tasks


def test_development_tasks_with_a_checked_scene_are_listed():
    listed = tasks.available()
    assert len(listed) > 200 and {t["relation"] for t in listed} == {"in", "on"}
    task, scene, text = tasks.load_task(listed[0]["id"])
    assert task["text"] == listed[0]["text"] and json.loads(text) == scene and {"object", "target"} <= set(scene)


def test_default_key_names_object_relation_target_and_id():
    task = tasks.load_task("dev_v0_0011")[0]
    assert tasks.default_key(task) == "toy_in_bowl_0011"


def test_a_task_file_of_ones_own_builds_a_suite(tmp_path):
    # the scene of a development task under another sentence and id, as a stand-in for a scene from any source
    task, scene, _ = tasks.load_task("dev_v0_0115")
    own = tmp_path / "own_task.json"
    own.write_text(
        json.dumps(
            dict(
                id="own_0001", text="stack the orange cube on the yellow block", contract=task["contract"], scene=scene
            )
        )
    )
    loaded, loaded_scene, _ = tasks.load_task(str(own))
    assert loaded["id"] == "own_0001" and loaded_scene == scene
    ctx = plan.context_for(str(own))
    assert ctx["task"]["text"].startswith("stack") and task["contract"]["object_name"] in ctx["offered"]
    # the smallest plan code accepts: the object factor alone, every other family explained away
    families = [f for f in plan.FAMILIES if f != "object_differs"]
    written = dict(
        factors=[
            dict(
                name="other_objects",
                family="object_differs",
                real_world_cause="another object",
                how_it_shows="other sizes",
                sets="object_variant",
                levels=[
                    dict(label="the original", objects=[task["contract"]["object_name"]]),
                    dict(
                        label="two others",
                        objects=[n for n in ctx["offered"] if n != task["contract"]["object_name"]][:2],
                    ),
                ],
                default_level=0,
            )
        ],
        not_applicable=[dict(family=f, why="left out of this test") for f in families],
    )
    saved = dict(task=ctx["task"], base_scene=ctx["base"], offered_objects=ctx["offered"], plan=written)
    assert (
        plan.validate(written, offered=ctx["offered"], original=task["contract"]["object_name"], context=ctx)[0] == []
    )
    suite_plan, records, scenes = build.build_suite(saved, "own_0001", size=build.scaled(0.1))
    assert sum(f["source"] == "standard" for f in suite_plan["factors"]) == 12 and len(scenes) > 200
    assert all(s["id"].startswith("own_0001-") and s["relation"] == "on" for s in scenes)


def test_a_suite_without_a_planner_holds_the_standard_conditions_and_a_random_pool():
    saved = plan.baseline_plan("cube_plain", "dev_v0_0115")
    suite_plan, records, scenes = build.build_suite(saved, "cube_plain", size=build.scaled(0.1))
    assert [f["source"] for f in suite_plan["factors"]].count("standard") == 12 and len(suite_plan["factors"]) == 13
    pool = [r for r in records if r["mode"] == "sweep" and r["varied"] == "other_objects" and r["status"] == "built"]
    assert len(pool) == build.scaled(0.1)["pool"] and len({r["object"] for r in pool}) > 15
    assert saved["dollars"] == 0.0 and saved["attempts"] == []


def test_an_object_the_model_never_wrote_before_still_gets_a_plan_and_a_suite(tmp_path):
    task, scene, _ = tasks.load_task("dev_v0_0011")
    contract = dict(task["contract"], object="brass harmonica", object_name="harmonica")
    own = tmp_path / "harmonica.json"
    own.write_text(
        json.dumps(
            dict(
                id="harmonica_in_bowl",
                text="put the brass harmonica in the white bowl",
                contract=contract,
                scene=scene,
            )
        )
    )
    ctx = plan.context_for(str(own))
    assert "harmonica" not in ctx["library"]["objects"] and "harmonica" in ctx["offered"]
    text = plan.prompt(ctx["task"]["text"], ctx["base"], contract, ctx["sizes"], ctx["library"], ctx["offered"])
    assert "harmonica 5x5x6" in text and 'The default level must be exactly ["harmonica"]' in text
    saved = plan.baseline_plan("harmonica_in_bowl", str(own))
    _, records, scenes = build.build_suite(saved, "harmonica_in_bowl", size=build.scaled(0.1))
    assert sum(r["mode"] == "default" and r["status"] == "built" for r in records) == build.scaled(0.1)["default_pool"]
    assert all(r["object"] == "harmonica" for r in records if r["mode"] == "default") and len(scenes) > 200
