"""The verdict rule on cells whose answer is known, and the example reports against their saved copies."""

import hashlib
import json

import pytest

from scenesuite import regions, report, runs, verdict

POLICY = "p"


def rows(n, policy_wins, reference_wins, later_wins=0):
    """n settled scenes: the first `policy_wins` solved by the policy, the next `later_wins` only with more time, and
    the first `reference_wins` solved by the reference."""
    out = []
    for k in range(n):
        row = dict(stage3=True, scripted=True, reference=k < reference_wins, policy={POLICY: k < policy_wins})
        if policy_wins <= k < policy_wins + later_wins:
            row["more_time"] = {POLICY: True}
        out.append(row)
    return out


@pytest.fixture(scope="module")
def default():
    return verdict.cell(rows(200, 200, 200), [POLICY], None)


@pytest.mark.parametrize(
    ("cell_rows", "expected"),
    [
        (rows(40, 39, 40), "no effect"),  # one failure in forty is within chance
        (rows(40, 20, 40), "policy weakness"),  # the policy halves, the reference is untouched
        (rows(40, 20, 38), "policy weakness"),  # the reference shares a tenth of the drop
        (rows(40, 20, 28), "mixed"),  # it shares three fifths
        (rows(40, 20, 22), "shared limit"),  # it shares nine tenths
        (rows(40, 10, 40, later_wins=20), "slow, not wrong"),  # two thirds of the failures pass with more time
        (rows(40, 10, 40, later_wins=10), "policy weakness"),  # a third of them do
    ],
)
def test_verdict_of_a_known_cell(default, cell_rows, expected):
    assert verdict.cell(cell_rows, [POLICY], default)["verdict"] == expected


def test_a_cell_without_reference_runs_says_so(default):
    cell_rows = [dict(r, reference=None) for r in rows(40, 10, 0)]
    assert verdict.cell(cell_rows, [POLICY], default)["verdict"] == "no reference"


def test_scenes_that_do_not_settle_are_left_out(default):
    cell_rows = rows(40, 20, 40) + [dict(stage3=False, policy={})] * 10
    got = verdict.cell(cell_rows, [POLICY], default)
    assert got["scenes"] == 40 and got["policy_percent"] == 50.0


def test_copes_better_marks_a_policy_that_beats_the_reference(default):
    got = verdict.cell(rows(40, 38, 8), [POLICY], default)
    assert got["verdict"] == "no effect" and got["copes_better"] is True


def test_interval_holds_the_rate():
    assert verdict.wilson(20, 40) == [35.2, 64.8]
    assert verdict.wilson(0, 0) is None


# fingerprints of the verdict tables and weak regions the research code produced on 2026-12-10 from the same outcomes
RESEARCH = {
    "marker_in_mug": (
        "8800a3b58a5d91d5cfdb1536564afd7994e9a11771a5ae0e89c46dea8a91b11d",
        "6c37cdfae751396b46263dcbb27547244b0901368ad8c8a80e9e30e5671c931e",
    ),
    "spoon_on_plate": (
        "5dcbe880448cd545c1155d7029d411f2046d1267080617245fd599a701194ba2",
        "16c3ecefce351f39941d208619af241aa993dd22bc9ac64a54eed8415a8487e7",
    ),
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(json.loads(json.dumps(value)), sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize("key", list(RESEARCH))
def test_the_first_examples_come_out_as_the_research_code_had_them(key):
    _, made, suite_plan, records = report.rebuilt(key)
    outcomes = runs.read_json(runs.run_dir(key) / "outcomes_main.json.gz")["rows"]
    table = verdict.table(made["task_key"], suite_plan, records, outcomes)
    found = regions.search(made["task_key"], suite_plan, records, outcomes)
    assert (fingerprint(table), fingerprint(found)) == RESEARCH[key]
    verdicts = {f["factor"]: f["verdict"] for f in report.findings(table)}
    assert verdicts["reading_jitter"] == "policy weakness" and verdicts["command_delay"] == "slow, not wrong"


def test_a_second_draw_is_pooled_and_checks_the_first():
    one = report.make("marker_in_mug", "three", {"better_s0", "better_s1"})
    two = report.make("marker_in_mug", "three", {"better_s0", "better_s1"}, second="marker_in_mug_draw2")
    assert one["replicate"] is None and two["draws"] == ["marker_in_mug", "marker_in_mug_draw2"]
    assert two["nothing_changed"]["scenes"] == 2 * one["nothing_changed"]["scenes"]
    cell = lambda r: r["table"]["factors"][0]["levels"][-1]  # noqa: E731
    assert (
        cell(two)["scenes"] == 2 * cell(one)["scenes"]
        and cell(two)["policy_interval"][1] - cell(two)["policy_interval"][0]
        < cell(one)["policy_interval"][1] - cell(one)["policy_interval"][0]
    )
    assert two["replicate"]["agreement"]["cells"] == sum(len(f["levels"]) for f in two["table"]["factors"])
    assert two["replicate"]["regions"]["regions"] == len(one["weak_regions"]["one_quantity"]) > 0
    assert all(len(lv["draws"]) == 2 for f in two["findings"] for lv in f["levels"])
    with pytest.raises(ValueError, match="not another draw"):
        report.make("marker_in_mug", "three", second="spoon_on_plate_draw2")


def test_a_factor_that_sets_several_settings_at_once_gets_its_cells():
    # the toothpaste plan holds a factor that moves two settings together
    _, made, suite_plan, records = report.rebuilt("toothpaste_in_cup_2001")
    joint = [f for f in suite_plan["factors"] if isinstance(f.get("sets"), list)]
    assert joint, "this plan is the example of a factor setting a list"
    outcomes = runs.read_json(runs.run_dir("toothpaste_in_cup_2001") / "outcomes_three.json.gz")["rows"]
    table = verdict.table(made["task_key"], suite_plan, records, outcomes, {"better_s0"})
    cells = next(f for f in table["factors"] if f["name"] == joint[0]["name"])["levels"]
    assert len(cells) == len(joint[0]["levels"]) - 1 and all(c["scenes"] > 0 for c in cells)
