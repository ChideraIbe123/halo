"""The verdict rule on cells whose answer is known, and the example reports against their saved copies."""

import json

import pytest

from scenesuite import report, runs, verdict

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


@pytest.mark.parametrize("key", ["marker_in_mug", "spoon_on_plate"])
def test_example_report_is_reproduced(key):
    saved = runs.read_json(runs.run_dir(key) / "report_main.json")
    assert json.loads(json.dumps(report.make(key))) == saved
    verdicts = {f["factor"]: f["verdict"] for f in saved["findings"]}
    assert verdicts["reading_jitter"] == "policy weakness" and verdicts["command_delay"] == "slow, not wrong"
