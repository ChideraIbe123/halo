"""The policy retest's result file, tables and chart (no simulator, no model).

    python -m scenespec.policy.retest_report --work <folder with pile summaries, neutral1_rows.json, correct/rounds.json, neutral2_rows.json> --out scenespec/results/policy_retest_v0.json --material competition/writeup_material
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402

OLD = {"base_plain": 12.0, "base_fewshot": 3.6, "ours": 3.2, "nall_s0": 6.8, "nall_s1": 4.6, "scripted": 86.4}          # scenespec/results/policy_neutral_v0.json
FACT = 'With layouts equal, the scene writer changes the policy result by about 3 points (53.4, 56.4 and 54.4 on the second neutral test), and the entry gives no edge.'
WITHDRAWN = 'Withdrawn (2026-12-07): the earlier claim that the scenes our model writes train a usable policy. These numbers were measured on scenes our model laid out; the neutral tests are the ones that count.'
ONE = "Where the test scenes came from: the first neutral test (seed 20261209; 660 drawn, 500 kept), 500 scenes that no model wrote (names in no training scene, sizes drawn inside the reference range, targets from the reviewed list, positions and yaw drawn at random; kept on checker stages 1 to 3)."
TWO = "Where the test scenes came from: the second neutral test (seed 20261210; 666 drawn, 500 kept), 500 more scenes that no model wrote, built by the same rules with a new seed and names that are in neither the first neutral test nor any training scene; run once, after every policy was final."
PILES = (("base_plain", "Base Gemma's scenes, plain prompt"), ("base_fewshot", "Base Gemma's scenes, few-shot prompt"), ("ours", "Our model's scenes, same 2,000 sentences"))


def share(rows, name):
    passed = sum(r["policy"][name] for r in rows)
    return dict(passed=passed, of=len(rows), percent=round(100 * passed / len(rows), 1))


def table(path, header, lines, notes):
    with open(path.with_suffix(".csv"), "w", newline="") as file:
        csv.writer(file).writerows([header] + lines)
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(v) for v in line) + " |" for line in lines] + [""] + notes + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--material", required=True)
    args = ap.parse_args()
    work, material = Path(args.work), Path(args.material)
    load = lambda p: json.loads((work / p).read_text())      # noqa: E731
    one = load("neutral1_rows.json")
    piles = dict(training=load("pile_train/summary.json"), **{key: load(f"pile_eq_{key}/summary.json") for key, _ in PILES})
    sizes = {"50": 50, "200": 200, "1000": 1000, "all": piles["training"]["scripted_arm_succeeded"]}
    curve = {size: {f"seed {s}": share(one, f"n{size}_s{s}") for s in (0, 1)} for size in sizes}
    for size in curve:
        curve[size]["mean_percent"] = round((curve[size]["seed 0"]["percent"] + curve[size]["seed 1"]["percent"]) / 2, 1)
    equal = {key: share(one, f"eq_{key}_all_s0") for key, _ in PILES}
    rounds = load("correct/rounds.json") if (work / "correct/rounds.json").exists() else None
    final = None
    if (work / "neutral2_rows.json").exists():
        two = load("neutral2_rows.json")
        scripted = sum(r["scripted"] for r in two)
        final = dict(scripted_controller=dict(passed=scripted, of=len(two), percent=round(100 * scripted / len(two), 1)), **{name: share(two, name) for name in two[0]["policy"]})
    out = dict(note="Policy retest on resampled layouts (DECISIONS.md, 2026-12-07 evening): a descriptive report with no pass or fail rule. The layout sampler keeps a verified scene's object, size and target and redraws positions and yaw at random; "
                    "the scripted arm is recorded again; behavior cloning as in the policy test (same network, state, action, idle-frame rule and settings). Everything ran on the Mac's processor; no GPU job and no model call.",
               piles=piles, training_scenes=sizes, first_neutral_test=dict(where=ONE, scripted_controller_percent=OLD["scripted"], resampled_layouts=curve, before_the_layout_fix=dict(all_scenes_seed_0=OLD["nall_s0"], all_scenes_seed_1=OLD["nall_s1"]),
                                                                           equal_layouts=dict(resampled=equal, before_the_layout_fix={key: OLD[key] for key, _ in PILES})),
               correction_rounds=rounds, second_neutral_test=dict(where=TWO, scenes=json.loads(Path("scenespec/policy/neutral2_v0.summary.json").read_text()), success=final))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    text = []
    header = ["training scenes (resampled layouts)", "seed 0, percent", "seed 1, percent", "mean, percent", "all scenes policy before the layout fix (seed 0 / seed 1), percent"]
    lines = [[f"{sizes[size]:,}", curve[size]["seed 0"]["percent"], curve[size]["seed 1"]["percent"], curve[size]["mean_percent"], f'{OLD["nall_s0"]} / {OLD["nall_s1"]}' if size == "all" else ""] for size in sizes]
    lines.append(["Scripted controller (ceiling)", OLD["scripted"], OLD["scripted"], OLD["scripted"], ""])
    text += ["Policies trained on scenes with resampled layouts, on the first neutral test (the working test)", ""] + table(material / "17_policy_retest", header, lines, [ONE])
    header = ["policy trained on", "recordings after resampling", "resampled layouts, percent", "before the layout fix, percent"]
    lines = [[label, piles[key]["scripted_arm_succeeded"], equal[key]["percent"], OLD[key]] for key, label in PILES]
    text += ["Equal layouts for the three scene writers (one policy a pile, seed 0), on the first neutral test", ""] + table(material / "17_policy_retest_equal_layouts", header, lines, [ONE])
    if rounds:
        header = ["round", "seed 0, percent", "seed 1, percent", "mean, percent", "training pairs (seed 0)", "minutes since the first round began"]
        lines = [[r["round"], r["first_neutral_test"]["nall_s0"], r["first_neutral_test"]["nall_s1"], round(sum(r["first_neutral_test"].values()) / 2, 1), r["pairs"]["nall_s0"], r["minutes"]] for r in rounds["rounds"]]
        text += [f'Correction rounds with the scripted controller as the teacher (all scenes policies); stopped because: {rounds["stopped_because"]}', ""] + table(material / "17_policy_retest_rounds", header, lines, [ONE])
    if final:
        header = ["final policy", "second neutral test, percent", "passed of 500"]
        names = {"final_nall_s0": "All scenes, resampled layouts, after the correction rounds, seed 0", "final_nall_s1": "All scenes, resampled layouts, after the correction rounds, seed 1",
                 **{f"eq_{key}_all_s0": f"{label}, resampled layouts" for key, label in PILES}}
        lines = [["Scripted controller (ceiling)", final["scripted_controller"]["percent"], final["scripted_controller"]["passed"]]] + [[names.get(k, k), v["percent"], v["passed"]] for k, v in final.items() if k != "scripted_controller"]
        text += ["Final policies on the second neutral test, run once: the numbers to quote", ""] + table(material / "17_policy_retest_final", header, lines, [TWO])
    text += [FACT, "", WITHDRAWN, ""]
    text += ["Descriptive report, no pass or fail rule. Source: scenespec/results/policy_retest_v0.json (scenespec/policy/retest_report.py)."]
    (material / "17_policy_retest.md").write_text("\n".join(text) + "\n")
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, gridspec_kw=dict(width_ratios=[1.15, 1]))
    xs = [sizes[size] for size in sizes]
    left.plot(xs, [curve[size]["mean_percent"] for size in sizes], "-o", color="#1a73e8", label="Resampled layouts (mean of two seeds)")
    for seed in (0, 1):
        left.scatter(xs, [curve[size][f"seed {seed}"]["percent"] for size in sizes], s=14, color="#1a73e8", alpha=0.45)
    for x, size in zip(xs, sizes):
        left.annotate(f'{curve[size]["mean_percent"]:g}', (x, curve[size]["mean_percent"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color="#1a73e8")
    left.scatter([xs[-1]] * 2, [OLD["nall_s0"], OLD["nall_s1"]], marker="x", color="#d93025", label="Before the layout fix (all scenes, two seeds)")
    if rounds and len(rounds["rounds"]) > 1:
        last = rounds["rounds"][-1]
        value = round(sum(last["first_neutral_test"].values()) / 2, 1)
        left.scatter([xs[-1]], [value], marker="*", s=90, color="#188038", label=f'After {rounds["rounds_run"]} correction rounds')
        left.annotate(f"{value:g}", (xs[-1], value), textcoords="offset points", xytext=(-14, 4), ha="center", fontsize=9, color="#188038")
    left.axhline(OLD["scripted"], color="#444444", linestyle="--", linewidth=1)
    left.annotate(f'scripted controller: {OLD["scripted"]:g}', (xs[0], OLD["scripted"]), textcoords="offset points", xytext=(0, 4), fontsize=8, color="#444444")
    left.set_xscale("log")
    left.set_xticks(xs)
    left.set_xticklabels([f"{x:,}" for x in xs])
    left.set_xlabel("Training scenes")
    left.set_ylabel("Scenes where the learned policy succeeds (percent)")
    left.set_ylim(0, 100)
    left.set_title("First neutral test (scenes no model wrote)", fontsize=10, loc="left")
    left.legend(loc="center right", fontsize=8, frameon=False)
    labels = ["Base Gemma,\nplain", "Base Gemma,\nfew-shot", "Our model,\nsame sentences"]
    positions = range(3)
    for offset, values, colour, label in ((-0.2, [OLD[key] for key, _ in PILES], "#f4c7c3", "Before the layout fix"), (0.2, [equal[key]["percent"] for key, _ in PILES], "#1a73e8", "Resampled layouts")):
        right.bar([x + offset for x in positions], values, 0.38, color=colour, label=label)
        for x, v in zip(positions, values):
            right.annotate(f"{v:g}", (x + offset, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
    right.set_xticks(list(positions))
    right.set_xticklabels(labels, fontsize=9)
    right.set_ylim(0, 100)
    right.set_xlabel("Whose scenes the policy was trained on")
    right.set_title("Equal layouts for the three writers, first neutral test", fontsize=10, loc="left")
    right.legend(loc="upper left", fontsize=8, frameon=False)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(material / "17_policy_retest.png")
    print(json.dumps(dict(curve={k: (v["seed 0"]["percent"], v["seed 1"]["percent"], v["mean_percent"]) for k, v in curve.items()}, equal={k: v["percent"] for k, v in equal.items()}, final=final and {k: v["percent"] for k, v in final.items()})))


if __name__ == "__main__":
    main()
