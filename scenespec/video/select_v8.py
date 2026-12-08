"""Scenes for video v8 (fit failures), chosen by the participant's rules from saved dev answers only (needs MuJoCo for
the scripted arm).

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.video.select_v8 --out scenespec/video/shots_v8.json

Task id order is the dev set's own order: dev_v0 by id, then dev2_v0 by id. "The entry passes" is checker stages 1 to
3. The broken output, our failures, the failure bar and the real next to sim pair are taken from shots_v7.json.
"""
import argparse
import json
import math
import os
from pathlib import Path

from scenespec.controller import check_controller
from scenespec.geometry import STAGE4_UNSUPPORTED_OBJECTS, footprint_half_extents
from scenespec.spec import SpecError, parse_spec
from scenespec.video.select_v7 import BASE_DEV, DATA, ENTRY_DEV, REPO, read, results

HERE = Path(__file__).parent
HOOK = "dev_v0_0005"


def fit_measure(spec):
    """(object footprint, target opening) in metres, as the checker compares them: in a container the footprint at the
    object's yaw (its diagonal in a round one) against the inner width; on a surface the object's narrow side against
    the surface's width."""
    o, t = spec.object, spec.target
    if t.kind == "container":
        ex, ey = footprint_half_extents(spec)
        foot = math.hypot(o.size_m[0], o.size_m[1]) if t.footprint == "round" else 2 * max(ex, ey)
    else:
        foot = min(o.size_m[0], o.size_m[1])
    return foot, 2 * t.half_m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    ap.add_argument("--lying", action="store_true", help="video v11: the entry's object lies in its natural pose (height its smallest extent) and the entry's opening is wider than base's")
    args = ap.parse_args()
    men = Path(args.menagerie)
    tasks = read(DATA / "dev_v0_plus_dev2_v0.jsonl")
    order = sorted([t for t in tasks if t["id"].startswith("dev_v0_")], key=lambda t: t["id"]) + sorted([t for t in tasks if t["id"].startswith("dev2_v0_")], key=lambda t: t["id"])
    entry, base = json.loads((REPO / ENTRY_DEV).read_text()), json.loads((REPO / BASE_DEV).read_text())
    e_out, e_res = entry["donor_vote"]["donor_vote_outputs"], results(entry["donor_vote"])
    b_out, b_res = base["outputs"], results(base)
    v7 = json.loads((HERE / "shots_v7.json").read_text())

    def row(t, **more):
        b, e = parse_spec(b_out[t["id"]]["greedy"]), parse_spec(e_out[t["id"]]["greedy"])
        (bf, bo), (ef, eo) = fit_measure(b), fit_measure(e)
        return dict(id=t["id"], task=t, base_spec=b_out[t["id"]]["greedy"], spec=e_out[t["id"]]["greedy"], base_reason=b_res[t["id"]]["reason"], entry_reason=e_res[t["id"]]["reason"],
                    base_source=BASE_DEV, source=f"{ENTRY_DEV} (donor_vote_outputs)", base_footprint_m=round(bf, 3), base_opening_m=round(bo, 3), entry_footprint_m=round(ef, 3),
                    entry_opening_m=round(eo, 3), ratio=round(bf / bo, 2), target_kind=b.target.kind, **more)

    def arm(text, t):
        try:
            checks, _ = check_controller(parse_spec(text), t["contract"]["relation"], men)
        except Exception as error:      # noqa: BLE001 - the compiler refuses it: the scene cannot be built
            return None, type(error).__name__
        return checks, [k for k, v in checks.items() if not v]

    fit_first = [t for t in order if not b_res[t["id"]]["passed"] and b_res[t["id"]]["reason"].split(",")[0] == "stage2:object_fits_target" and e_res[t["id"]]["passed"]]
    ranked = []
    for t in fit_first:
        try:
            ranked.append(row(t))
        except SpecError:
            continue
    if args.lying:
        ranked = [r for r in ranked if min(json.loads(r["spec"])["object"]["size_m"]) == json.loads(r["spec"])["object"]["size_m"][2] and r["entry_opening_m"] > r["base_opening_m"]]
    ranked.sort(key=lambda r: -r["ratio"])
    worst, names, tried = [], set(), []
    for r in ranked:
        if r["task"]["object_name"] in names or r["task"]["object_name"] in STAGE4_UNSUPPORTED_OBJECTS:          # the gripper cannot hold these thin rods at all: not a fit failure
            continue
        checks, failed = arm(r["base_spec"], r["task"])
        tried.append(dict(id=r["id"], object=r["task"]["object_name"], ratio=r["ratio"], built=checks is not None, arm_failed=failed))
        if checks is None or not failed:
            continue
        names.add(r["task"]["object_name"])
        r["base_arm"], r["base_arm_failed"] = checks, failed
        r["entry_arm"] = arm(r["spec"], r["task"])[0]
        worst.append(r)
        if len(worst) == 10:          # candidates: the video takes the first 4 whose recorded run also fails where it is rendered
            break
    goal = next(t for t in order if not b_res[t["id"]]["passed"] and "not_in_goal_at_start" in b_res[t["id"]]["reason"].split(",")[0] and e_res[t["id"]]["passed"])
    goal_row = row(goal)
    goal_row["base_arm"], goal_row["base_arm_failed"] = arm(goal_row["base_spec"], goal)
    goal_row["entry_arm"] = arm(goal_row["spec"], goal)[0]
    hook = next((r for r in worst if r["id"] == HOOK), None)
    if hook is None:
        hook = row(next(t for t in order if t["id"] == HOOK))
        hook["base_arm"], hook["base_arm_failed"] = arm(hook["base_spec"], hook["task"])
        hook["entry_arm"] = arm(hook["spec"], hook["task"])[0]
    rules = dict(order="Task id order is the dev set's own order: dev_v0 by id, then dev2_v0 by id.",
                 worst_fit="Among dev tasks where base Gemma's first failed check is object_fits_target and the entry passes, ranked by the ratio of the object's footprint to the target's opening "
                           "(as the checker measures them: footprint at the object's yaw, its diagonal in a round container, against twice half_m; on a surface the narrow side against twice half_m); "
                           "the top 4 whose base scene builds and where the scripted arm fails at least one check, in the run recorded for the video; no object name twice; names stage 4 gives no verdict on (pen, pencil, straw, chopstick: the simulated gripper cannot hold them) skipped.",
                 lying=("Only tasks where the entry's object lies in its natural pose (its height is its smallest extent, not stood on end) and the entry's target opening is wider than base's; "
                        f"{len(ranked)} of the {len(fit_first)} qualify.") if args.lying else "",
                 already_in_goal="The first dev task where base Gemma's first failed check is not_in_goal_at_start and the entry passes.",
                 hook=f"{HOOK} (fork into the red bowl), named by the participant; " + ("it is among the 4 worst fits." if any(r["id"] == HOOK for r in worst) else "not among the 4 worst fits, labelled 'picked as the opening example'."),
                 broken=v7["rules"]["broken"], ours=v7["rules"]["ours"], real_next_to_sim=v7["rules"]["real_next_to_sim"])
    out = dict(rules=rules, hook=hook, hook_in_worst=any(r["id"] == HOOK for r in worst[:4]), worst_fit=worst[:4], worst_fit_candidates=worst, fit_failures=len(fit_first), fit_pool=len(ranked), fit_first_failures_total=v7["failure_bar"]["stage2:object_fits_target"],
               worst_fit_tried=tried, already_in_goal=goal_row, broken=v7["broken"], ours=v7["ours"], failure_bar=v7["failure_bar"], failures=v7["failures"], dev_tasks=v7["dev_tasks"],
               real_next_to_sim=v7["real_next_to_sim"])
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(hook=(hook["id"], hook["ratio"], hook["base_arm_failed"]), hook_in_worst=out["hook_in_worst"], fit_first_and_entry_passes=len(fit_first),
                          worst=[(r["id"], r["task"]["object_name"], r["task"]["target_name"], r["target_kind"], r["base_footprint_m"], r["base_opening_m"], r["entry_footprint_m"], r["entry_opening_m"], r["ratio"], r["base_arm_failed"]) for r in worst],
                          tried=tried, goal=(goal_row["id"], goal["text"], goal_row["base_arm_failed"])), indent=1))


if __name__ == "__main__":
    main()
