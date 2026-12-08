"""The policy test's table, chart and result file, from the saved test rows (no simulator, no model).

    python -m scenespec.policy.report --rows <test rows.json> --training <training.json> --split scenespec/policy/split_v0.json --out scenespec/results/policy_v0.json --material competition/writeup_material
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402

SETS = (("test_one", "Test set one: 500 scenes, object names in no training scene"), ("test_two", "Test set two: 300 scenes, training names in new layouts"))
SIZES = ("50", "200", "1000", "all")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--training", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--material", required=True)
    ap.add_argument("--extra", default="", help="a JSON file whose content is added to the result file under 'more'")
    args = ap.parse_args()
    rows, training, split = json.loads(Path(args.rows).read_text()), json.loads(Path(args.training).read_text()), json.loads(Path(args.split).read_text())
    count = {size: (training["policies"][f"n{size}_s0"]["training_scenes"]) for size in SIZES}
    table, failed = {}, {}
    for name, _ in SETS:
        for size in SIZES:
            cell = {}
            for seed in (0, 1):
                mine = [r for r in rows if r["set"] == name and r["policy"] == f"n{size}_s{seed}"]
                cell[f"seed {seed}"] = dict(passed=sum(r["success"] for r in mine), of=len(mine), percent=round(100 * sum(r["success"] for r in mine) / len(mine), 1))
                failed[f"{name} | n{size}_s{seed}"] = dict(collections.Counter(f for r in mine for f in r["failed"]))
            cell["mean_percent"] = round((cell["seed 0"]["percent"] + cell["seed 1"]["percent"]) / 2, 1)
            table.setdefault(name, {})[size] = cell
    one = table["test_one"]
    gain = round(one["all"]["mean_percent"] - one["50"]["mean_percent"], 1)
    rule = dict(text="worth showing only if the policy trained on all scenes succeeds on half or more of test set one, and beats the 50 scene policy there by 15 points or more",
                all_scenes_mean_percent=one["all"]["mean_percent"], fifty_scenes_mean_percent=one["50"]["mean_percent"], gain_points_mean_of_two_seeds=gain,
                gain_points_by_seed={f"seed {s}": round(one["all"][f"seed {s}"]["percent"] - one["50"][f"seed {s}"]["percent"], 1) for s in (0, 1)},
                half_or_more=one["all"]["mean_percent"] >= 50, beats_fifty_by_15=gain >= 15, met=one["all"]["mean_percent"] >= 50 and gain >= 15)
    out = dict(note="Policy test, an extension (DECISIONS.md, 2026-12-07). Behavior cloning of the scripted controller in scale-run scenes written by the v11 seed 0 adapter with the fast donors; no camera; closed loop in MuJoCo; success is the stage 4 test. Both test sets were run once.",
               recordings=dict(scenes=training["recorded_scenes"], scripted_controller_succeeded=training["controller_finished"], pairs_recorded=1162728, pairs_used_after_idle_frames_are_left_out=training["pairs_used"], frames_a_second=15),
               split=dict(split["counts"], validation=len(split["validation"])), network=training["network"], training=dict(steps=training["steps"], batch=training["batch"], learning_rate=training["learning_rate"], where="the Mac's processor", policies=training["policies"]),
               training_scenes=count, success=table, failed_checks=failed,
               ceiling=dict(on_the_test_scenes="100 percent by selection: the test scenes are scenes where the scripted controller succeeded (replayed: 5,383 of 5,383)", scale_run_without_that_filter=dict(judged=5482, passed=5383, percent=98.2)),
               validation=dict(scenes=100, policy="1,000 scenes, seed 0", every_frame=56, idle_rule_first_form=73, idle_rule_final=93), rule=rule)
    if args.extra:
        out["more"] = json.loads(Path(args.extra).read_text())
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    material = Path(args.material)
    header = ["training scenes", "test set one: seed 0", "seed 1", "mean", "test set two: seed 0", "seed 1", "mean"]
    lines = [[count[size]] + [table[name][size][k]["percent"] if k != "mean" else table[name][size]["mean_percent"] for name, _ in SETS for k in ("seed 0", "seed 1", "mean")] for size in SIZES]
    lines.append(["scripted controller (ceiling, by selection)", 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
    with open(material / "10_policy_success.csv", "w", newline="") as file:
        csv.writer(file).writerows([header] + lines)
    text = ["Measured on scenes our model laid out; not a scaling result. The numbers to quote are in 17_policy_retest.md.", "",
            "| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(v) for v in line) + " |" for line in lines]
    text += ["", "Percent of scenes where the learned policy passes the stage 4 test, closed loop. Test set one: 500 scenes with object names in no training scene. Test set two: 300 scenes with training names in new layouts.",
             f'Rule: {rule["text"]}. All scenes {rule["all_scenes_mean_percent"]}, 50 scenes {rule["fifty_scenes_mean_percent"]}, gain {gain} points (mean of two seeds): {"met" if rule["met"] else "not met"}.',
             'Withdrawn (2026-12-07): the earlier claim that the scenes our model writes train a usable policy. These numbers were measured on scenes our model laid out; the neutral tests are the ones that count.', "",
             "Where the test scenes came from: both test sets are scale-run scenes written by our own model (the v11 adapter with the fast donors) in which the scripted controller succeeded. That favours a policy trained on our model's scenes; the neutral test (14_policy_neutral.md) uses scenes no model wrote.",
             "Source: scenespec/results/policy_v0.json (scenespec/policy/report.py)."]
    (material / "10_policy_success.md").write_text("\n".join(text) + "\n")
    figure, axis = plt.subplots(figsize=(8, 4.8), dpi=150)
    for (name, label), colour in zip(SETS, ("#1a73e8", "#9aa0a6")):
        xs = [count[size] for size in SIZES]
        mean = [table[name][size]["mean_percent"] for size in SIZES]
        axis.plot(xs, mean, "-o", color=colour, label=label + " (mean of two seeds)")
        for seed in (0, 1):
            axis.scatter(xs, [table[name][size][f"seed {seed}"]["percent"] for size in SIZES], s=14, color=colour, alpha=0.45)
        for x, y in zip(xs, mean):
            axis.annotate(f"{y:g}", (x, y), textcoords="offset points", xytext=(0, 8 if name == "test_two" else -14), ha="center", fontsize=9, color=colour)
    axis.axhline(100, color="#444444", linestyle="--", linewidth=1)
    axis.annotate("scripted controller on these scenes: 100 (by selection)", (count["50"], 100), textcoords="offset points", xytext=(0, -12), fontsize=8, color="#444444")
    axis.set_xscale("log")
    axis.set_xticks([count[size] for size in SIZES])
    axis.set_xticklabels([f"{count[size]:,}" for size in SIZES])
    axis.set_xlabel("Training scenes (scenes written by our model, recorded with the scripted controller)")
    axis.set_ylabel("Scenes where the learned policy succeeds (percent)")
    axis.set_title("Measured on scenes our model laid out; not a scaling result", fontsize=9, loc="left")
    axis.set_ylim(0, 108)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower right", fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(material / "10_policy_success.png")
    print(json.dumps(dict(success={n: {s: (table[n][s]["seed 0"]["passed"], table[n][s]["seed 1"]["passed"], table[n][s]["mean_percent"]) for s in SIZES} for n, _ in SETS}, rule=rule)))


if __name__ == "__main__":
    main()
