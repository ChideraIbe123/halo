"""The breadth report on the committed run: counts add up and the groups are the planner's."""

from scenesuite import breadth, runs


def test_breadth_report_counts_add_up():
    result = breadth.report("breadth_240", "three", {"better_s0", "better_s1"})
    assert result["policies"] == ["better_s0", "better_s1"] and result["read"] <= result["sentences"] == 240
    assert result["usable"]["tuned"] == result["scenes_run"] > result["usable"]["base"]
    assert result["overall"]["n"] == 2 * result["scenes_the_scripted_controller_solves"]
    assert (
        set(result["by_group"]) <= set(breadth.GROUPS)
        and sum(g["n"] for g in result["by_group"].values()) == result["overall"]["n"]
    )
    assert sum(g["n"] for g in result["by_relation"].values()) == result["overall"]["n"]
    assert any("small" in line for line in breadth.lines(result))


def test_rate_gives_percent_and_interval():
    assert breadth.rate(20, 40) == dict(n=40, percent=50.0, interval=[35.2, 64.8])
    assert breadth.rate(0, 0)["percent"] is None


def test_planner_tasks_cover_every_group_equally():
    tasks = runs.read_json(runs.run_dir("breadth_240") / "tasks.json")["tasks"]
    assert {sum(t["group"] == g for t in tasks) for g in breadth.GROUPS} == {30}
