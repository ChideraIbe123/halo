"""Material for the writeup, data only: every table and chart of competition/writeup_material/ rebuilt from the
result files and logs of the repo. No model is run and nothing is scored. Needs matplotlib and Pillow.

    python -m scenespec.analysis.writeup_material [--pictures <folder with pictures.json, pictures/ and scenes.jsonl of the scale run>]

The two rule tables (rules_not_met, rules_met) are collected by hand from project_logs/DECISIONS.md; each row names
the section it was read from. Cells marked "pending" wait for a job that had not finished when this was written.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402 - the backend is chosen first
from PIL import Image      # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RESULTS, DATA, OUT = REPO / "scenespec/results", REPO / "scenespec/data", REPO / "competition/writeup_material"
PENDING = "pending"
BASE, OURS, OTHER = "#9aa0a6", "#1a73e8", "#c5cae9"
PICTURES = ("droid_01164", "droid_00186", "droid_03077", "droid_03233", "droid_00935", "droid_01434", "droid_02463", "droid_03554", "gen_20261207_01352", "gen_20261207_00806", "gen_20261207_00744", "droid_00746")

# Collected by hand from project_logs/DECISIONS.md (the section heading is the source). Numbers as logged there.
RULES_NOT_MET = [
    ("2026-12-02", "v4: two-pass with a size hint", "carried forward only if it beats v3 on the dev sets", "does not beat v3 on either dev set (counts in GEMMA_LOG.md)", "not met; v3 stays", "2026-12-02. v4: two-pass with a size hint"),
    ("2026-12-02", "Inference variants on v3: median splice, strength 0.75, splice B, hint splice, consensus, hint pick",
     "a wrapper or a strength setting becomes a candidate only if it beats v3 on the unseen objects of the first dev set, on the second dev set, and on the pooled 257",
     "median splice: ahead on dev unseen and on the pooled 257, tie on the second dev set; strength 0.75: ahead on both unseen sets, behind on the pooled 257; the others lose on the second dev set", "not met; no variant is a candidate",
     "2026-12-02, late. Outcome of the inference variants"),
    ("2026-12-03", "v5 (more names) and its second seed", "end-game rule: the final model is chosen on the pooled 257, one try; on a tie the simpler method wins", "v5 198 and 194 of 257, v3u 196", "tied; v3u stays",
     "2026-12-03, morning. v6 not adopted; seed noise"),
    ("2026-12-03", "v6a and v6b (trained on base Gemma's own checked answers)", "end-game rule, as above", "v6a 189, v6b 172, v3u 196 of 257", "not adopted", "2026-12-03, early morning / morning"),
    ("2026-12-03", "Three-way size vote, version A (v3u answer with the voted size, no check)", "wrapper rule: beats v3u on dev unseen objects, not below it on the second dev set, ahead on the pooled 257 by 8 or more",
     "A 200 against 196 (versions B 211, C 214, D 213 met the rule)", "A not met", "2026-12-03, morning. v6 not adopted; seed noise; wrapper rule restated"),
    ("2026-12-03", "v7 (v3u rows with voted sizes), two seeds", "mean of two seeds 204 or more on the pooled 257 and not below 51 on the second dev set", "205 and 199 (mean 202); second dev 50 and 44", "not met; v3u stays",
     "2026-12-03 (v7 rule and outcome)"),
    ("2026-12-03", "v8 (one adapter, two views), two seeds", "mean self-vote 204 or more on the pooled 257, not below 51 on the second dev set, teacher view alone 190 or more",
     "self-vote 199 and 206 (mean 202.5); second dev 48 and 49; teacher view 199 and 187", "not met on two of three conditions; v3u stays", "2026-12-03, afternoon. The single model is not frozen"),
    ("2026-12-03", "Fourth voter (thinking voter, web size table)", "added only if the four-way vote beats the three-way vote on the pooled 257 by 4 or more and is not below it on the second dev set",
     "thinking voter: 140 of 157 answers unfinished in 1,536 tokens; web table pilot: 72 of 146 names covered, 32 of 72 inside the reviewed range; no fourth voter scored", "rule not applied; both stopped",
     "2026-12-03, afternoon / evening"),
    ("2026-12-03", "v9 (advantage-conditioned training), two seeds", "mean of two seeds 204 or more on the pooled 257 and not below 51 on the second dev set", "189 and 198 (mean 193.5); second dev 51 and 48", "not met; v3u stays",
     "2026-12-03, afternoon. v9: advantage-conditioned training"),
    ("2026-12-03", "Other voter sets", "a set replaces the three-way vote only if it beats 214 by 4 or more on the pooled 257 and is not below 52 on the second dev set", "best set 214", "not met",
     "2026-12-03, evening. v8 and v9 closed"),
    ("2026-12-03", "v10 (v3u rows plus broad rows), two seeds", "with the self-splice on, mean of two seeds 215 or more on the pooled 257 and not below 52 on the second dev set", "211 and 198 (mean 204.5); second dev 54 and 52",
     "not met; v3u stays", "2026-12-03, night (v10 rule and outcome)"),
    ("2026-12-04", "v11 (replay rows), first rule", "each of the four general checks within 1 point of base or better on each seed; self-splice mean 203 or more on the pooled 257 and 50 or more on dev2",
     "points against base: seed 0 MMLU -0.7, GSM8K 0.0, IFEval -1.0, tool +1.0; seed 1 MMLU -0.1, GSM8K -1.3, IFEval 0.0, tool 0.0", "missed (seed 1, GSM8K); the second rule passed (see rules met)",
     "2026-12-04, afternoon, outcome"),
    ("2026-12-04", "Parity check before the set A job", "the saved-answer path must reproduce the expected dev score before set A is run", "203 against the expected 204", "failed; no set A job was started that evening",
     "2026-12-04, evening, outcome"),
    ("2026-12-05", "Five donor vote (neighbors donor added)", "replaces the donor vote only if it scores 165 or more of 210 on set A and 213 or more on the pooled 257", "set A 166; dev 211", "not met (dev); neighbors donor closed",
     "2026-12-05, outcome; scenespec/results/five_donor_v0.json"),
    ("2026-12-06", "Ministral 3 8B, first try, two seeds", "no rule logged before the scores; judged by the participant", "general checks (MMLU, GSM8K, IFEval, tool): base 692, 227, 107, 162; seed 0 679, 215, 114, 161; seed 1 678, 183, 93, 157",
     "not an entry (participant's decision)", "2026-12-06, outcome / 2026-12-06, night; scenespec/results/trial_second_v1.json"),
    ("2026-12-06", "Ministral 3 8B, retry with three times the replay rows, two seeds",
     "ready for an entry only if, on both seeds, tool use is within 1 point of base or better and no other check is more than 2 points below base, and the mean dev score with the vote is 170 or more",
     "needed 672, 221, 103, 160; seed 0 686, 198, 112, 159; seed 1 673, 140, 106, 160; dev with the vote 178 and 183 (mean 180.5)", "not met (GSM8K on both seeds); Ministral closed",
     "2026-12-06, night, outcome; scenespec/results/trial_second_v2.json"),
    ("2026-12-06", "v12 candidate A: the v12 adapter alone, two seeds", "mean of two seeds: generated unseen 255 or more of 500, generated seen 430 or more of 500, set A 164 or more of 210, dev 212 or more of 257",
     "238.5, 447, 164.5, 194", "not met (generated unseen, dev)", "2026-12-06, night, outcome; scenespec/results/v12_v0.json"),
    ("2026-12-06", "v12 candidate B: the v12 adapter with the all tuned vote, two seeds", "as candidate A", "263.5, 447, 175, 206 (dev 204 and 208)", "not met (dev)", "2026-12-06, night, outcome; scenespec/results/v12_v0.json"),
    ("2026-12-06", "v13 (range rows, more scene rows, fit rows), two seeds", "mean of two seeds with the official method: dev 214 or more, generated seen 442 or more, generated unseen 250 or more, set A 170 or more",
     "dev 219 and 222 (mean 220.5); set A 168 and 170 (mean 169); generated items not run (the rule was already decided; 25 dollar limit)", "not met (set A, by 1 on the mean)",
     "2026-12-06, late; scenespec/results/v13_v0.json"),
]
RULES_MET = [
    ("2026-12-02", "v3u (v3's data with every old-name row kept)", "end-game rule: chosen on the pooled 257, one try", "196 against 190", "met; v3u replaces v3", "2026-12-02, night. v3u is the model going forward"),
    ("2026-12-03", "Three-way size vote, versions B, C and D", "wrapper rule: beats v3u on dev unseen objects, not below it on the second dev set, ahead on the pooled 257 by 8 or more", "B 211, C 214, D 213 against 196; second dev 52 against 51",
     "met; closed as a candidate on 2026-12-04 (it needs a second trained adapter)", "2026-12-03, morning; 2026-12-04, afternoon"),
    ("2026-12-03", "Self-splice on v3u", "wrapper rule, as above", "207 against 196 of 257; 62 against 52 on dev unseen objects; 52 against 51 on the second dev set", "met; official entry", "2026-12-03, evening, outcomes"),
    ("2026-12-04", "Donor vote on dev", "replaces the self-splice only if it beats it on dev unseen objects (62), is not below it on dev2 (52) and reaches 215 on the pooled 257", "215 of 257; 70 on dev unseen objects; 52 on dev2", "met at the bar",
     "2026-12-04, afternoon"),
    ("2026-12-04", "v11 (replay rows), second rule", "both seeds: tool use within 1 point of base or better and no other check more than 2 points below base", "seed 0 MMLU -0.7, GSM8K 0.0, IFEval -1.0, tool +1.0; seed 1 MMLU -0.1, GSM8K -1.3, IFEval 0.0, tool 0.0",
     "met; v11 seed 0 is the adapter", "2026-12-04, afternoon, outcome"),
    ("2026-12-04", "Donor vote on set A, scored once", "official only if it beats the self-splice on set A by 2 percent of the tasks or more, rounded up (5 of 210)", "157 against 147 of 210", "met; official method",
     "2026-12-04, night, outcome; scenespec/results/set_a_v0.json"),
    ("2026-12-06", "Three fast donors in place of four (no rule: a decision on run time)", "none: the four-donor run took 137 minutes on 1,000 generated items, over the 2 hour limit", "dev 214 against 213, set A 156 against 157, generated 654 against 653",
     "decision; three fast donors official", "2026-12-06, night"),
    ("2026-12-06", "v12 seed 0 on 1,000 new items (seed 20261208), official method", "replaces v11 seed 0 only if it passes at least 15 more of the 1,000 items and its seen bucket is not more than 5 below", "679 against 662; seen bucket 444 against 440",
     "met; the adapter is v12 seed 0", "2026-12-06, late, outcome; scenespec/results/confirm_v12_v0.json"),
]


def load(path):
    return json.loads(Path(path).read_text())


# One line per table: where its test scenes came from.
SCENES = {
    "1_base_vs_ours": "Test scenes: written by each model for the task sentences of dev (real DROID labels and swapped names, 257), held-out set A (210, names in no training set) and generated items (our generator, 1,000 a seed).",
    "2_leaderboard": "Test scenes: written by each listed model for the task sentences of dev, set A and the generated items of seed 20261206 (a 150-item subsample for the Nebius models).",
    "3_data_story": "No test scenes: counts of training rows.",
    "4_rules_not_met": "Test scenes: written by the adapter under test for the set named in each rule (dev, set A, generated items).",
    "4_rules_met": "Test scenes: written by the adapter under test for the set named in each rule (dev, set A, generated items, the multi-object tests).",
    "5_scale_run": "Scenes: written by the v11 seed 0 adapter with the fast donors for 6,000 task sentences (DROID labels and generated).",
    "5_pictures": "Scenes: 12 verified scenes of the scale run, written by the v11 seed 0 adapter.",
    "6_general_checks_gemma": "No scenes: MMLU, GSM8K, IFEval and tool-call prompts with no scene content.",
    "6_general_checks_ministral": "No scenes: MMLU, GSM8K, IFEval and tool-call prompts with no scene content.",
    "6_retrain_rehearsal": "Test scenes: written by each adapter for the 257 dev task sentences.",
    "7_contamination": "No scenes: task sentences and object names only.",
    "8_platform_usage": "No scenes: usage and cost records.",
}


def write_table(name, header, rows, source, caption=""):
    """One table as CSV and as markdown, with its source line under it."""
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    cell = lambda v: "" if v is None else str(v).replace("|", "/")      # noqa: E731
    lines = ([f"**{caption}**", ""] if caption else []) + ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    (OUT / f"{name}.md").write_text("\n".join(lines) + f"\n\n{SCENES[name]}\nSource: {source}\n")


def pct(passed, of):
    return round(100 * passed / of, 1)


def chart_base_vs_ours(v12, confirm, board):
    base = board["rows"]["Gemma 4 26B, plain prompt"]["sets"]
    vote, alone = v12["passed"]["information: v12 with the fast donors"]["seed 0"], v12["passed"]["A: v12 alone"]["seed 0"]
    c_base, c_ours = confirm["systems"]["base Gemma"]["plain"], confirm["systems"]["v12 seed 0"]
    groups = [("Dev\n257 tasks", base["dev"]["passed"], alone["dev"], vote["dev"], 257), ("Held-out set A\n210 tasks", base["set_a"]["passed"], alone["set_a"], vote["set_a"], 210),
              ("Generated items\nseed 20261206, 1,000", base["gen1000"]["passed"], alone["generated_unseen"] + alone["generated_seen"], vote["generated_unseen"] + vote["generated_seen"], 1000),
              ("New generated items\nseed 20261208, 1,000", c_base["passed"], c_ours["plain"]["passed"], c_ours["donor vote"]["passed"], 1000)]
    rows = [[g.replace("\n", ", "), b, pct(b, n), a, pct(a, n), o, pct(o, n), n] for g, b, a, o, n in groups]
    write_table("1_base_vs_ours", ["set", "base Gemma passed", "base Gemma percent", "adapter alone passed", "adapter alone percent", "official entry passed", "official entry percent", "tasks"], rows,
                "scenespec/results/leaderboard_v2.json (base Gemma on dev, set A, generated seed 20261206), scenespec/results/v12_v0.json (v12 seed 0), scenespec/results/confirm_v12_v0.json (seed 20261208)",
                "Percent of tasks whose single greedy answer passes checker stages 1 to 3. Ours: adapter v12 seed 0, the entry until 2026-12-07 (the entry now: 13_entry_now); official entry = with the donor vote of three fast donors.")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for k, (label, colour, col) in enumerate((("Base Gemma 4 26B", BASE, 2), ("Ours: adapter alone", OTHER, 4), ("Ours: official entry (adapter with the donor vote)", OURS, 6))):
        xs = [i + (k - 1) * 0.27 for i in range(len(rows))]
        bars = ax.bar(xs, [r[col] for r in rows], 0.26, label=label, color=colour)
        ax.bar_label(bars, fmt="%.1f", fontsize=11, padding=2)
    ax.set_xticks(range(len(rows)), [g[0] for g in groups], fontsize=11)
    ax.set_ylabel("Tasks passing checker stages 1 to 3 (percent)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=11, loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "1_base_vs_ours.png", dpi=160)
    plt.close(fig)


def leaderboard(v12, board, scale):
    ours_cost = scale["cost"]["dollars_per_verified_scene"]
    vote, alone, splice = (v12["passed"][k]["seed 0"] for k in ("information: v12 with the fast donors", "A: v12 alone", "self-splice"))
    rows = []
    for name, row in board["rows"].items():
        s = row["sets"]
        cell = lambda key, field="passed": s[key][field] if key in s and field in s[key] else None      # noqa: E731
        cost = next((s[k]["dollars_per_scene"] for k in ("gen1000", "dev", "gen150") if k in s and s[k].get("dollars_per_scene") is not None), None)
        rows.append([name, row["service"], cell("dev"), cell("set_a"), cell("gen1000"), cell("gen1000", "seen_passed"), cell("gen1000", "unseen_passed"), cell("gen150"), cost])
    at = next(i for i, r in enumerate(rows) if r[0].startswith("Ours: v11 seed 0 with the donor vote")) + 1
    gen = lambda d: d["generated_seen"] + d["generated_unseen"]      # noqa: E731
    rows[at:at] = [[f"Ours: v12 seed 0 {label}", "modal", d["dev"], d["set_a"], gen(d), d["generated_seen"], d["generated_unseen"], None, None]
                   for label, d in (("adapter alone", alone), ("with the self-splice", splice), ("with the donor vote of three fast donors (official entry now)", vote))]
    for r in rows:
        if r[0].startswith("Ours") and "donor vote" in r[0]:
            r[8] = ours_cost if "v11" in r[0] else None
    rows = [[r[0].replace("(official entry)", "of four donors (official entry until December 6)")] + r[1:] for r in rows]
    write_table("2_leaderboard", ["system", "service", "dev passed of 257", "set A passed of 210", "generated 1,000 passed", "generated seen of 500", "generated unseen of 500", "generated 150-item subsample passed", "dollars per scene"], rows,
                "scenespec/results/leaderboard_v2.json; v12 rows from scenespec/results/v12_v0.json; our dollars per scene from scenespec/results/scenes_at_scale_v0.json (per verified scene, v11 seed 0 with three fast donors, one H200). "
                "Generated items: seed 20261206. Empty cell: not run or not recorded.",
                "Stages 1 to 3, one answer per task. Set A and generated unseen-name ranges come from the OpenAI and xAI models, which flatters those two labs there.")
    short = lambda name: name.replace(" with the donor vote of three fast donors (official entry now)", ", donor vote (the entry)").replace(" with the donor vote of four donors (official entry until December 6)", ", donor vote (earlier entry)")      # noqa: E731
    panels = [(2, 257, "Dev, 257 tasks"), (4, 1000, "Generated items, seed 20261206, 1,000 tasks")]
    counts = [sum(r[col] is not None for r in rows) for col, _, _ in panels]
    fig, axes = plt.subplots(2, 1, figsize=(12, 0.36 * sum(counts) + 2.4), gridspec_kw=dict(height_ratios=counts))
    for ax, (col, of, title) in zip(axes, panels):
        shown = sorted((r for r in rows if r[col] is not None), key=lambda r: r[col])
        colours = [OURS if r[0].startswith("Ours") else BASE if r[0].startswith("Gemma") else OTHER for r in shown]
        bars = ax.barh([short(r[0]) for r in shown], [pct(r[col], of) for r in shown], color=colours)
        ax.bar_label(bars, labels=[f"{pct(r[col], of):.1f}" + (f"    ${r[8]:.4f} a scene" if r[8] is not None else "") for r in shown], fontsize=10, padding=3)
        ax.set_xlim(0, 125)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Tasks passing checker stages 1 to 3 (percent); dollars per scene where recorded", fontsize=11)
        ax.set_title(title, fontsize=13, loc="left")
        ax.tick_params(axis="y", labelsize=10)
        ax.margins(y=0.01)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "2_leaderboard.png", dpi=130)
    plt.close(fig)

def data_story():
    v11, v12, v13 = (load(DATA / f"sft_{v}_summary.json") for v in ("v11", "v12", "v13"))
    scene11, scene12 = v11["scene_rows"], v11["scene_rows"] + v12["scene_rows_new"]
    rows = [["Scene rows of v11 (answers that pass the checker, 146 object names)", scene11, scene11, scene11],
            ["Scene rows for further names (name swapped into a training row, size from the size table)", 0, v12["scene_rows_new"], v12["scene_rows_new"] + v13["scene_rows_new"]],
            ["Fit rows (object only just fits its container)", 0, 0, v13["fit_rows"]],
            ["Size rows (direct size question, typical size)", 0, v12["size_rows"], v12["size_rows"]],
            ["Range rows (smallest and largest typical size)", 0, 0, v13["range_rows"]],
            ["Replay rows (public prompts, base Gemma's own answers)", v11["replay_rows"], v12["replay_rows"], v13["replay_rows"]],
            ["Total rows", v11["rows"], v12["rows"], v13["rows"]],
            ["Replay share, percent", pct(v11["replay_rows"], v11["rows"]), v12["replay_share_percent"], v13["replay_share_percent"]],
            ["Object names with a scene row", 146, v12["scene_names_all"], v12["scene_names_all"]],
            ["Held-out names of the size table in any row", "", v12["held_out_names_in_any_new_row"], v13["held_out_names_in_any_new_row"]],
            ["Status", "entry until 2026-12-06", "entry now (seed 0)", "experiment: rule not met (set A)"]]
    assert scene12 + v12["size_rows"] + v12["replay_rows"] == v12["rows"]
    write_table("3_data_story", ["kind of row", "v11", "v12", "v13 (for information)"], rows,
                "scenespec/data/sft_v11_summary.json, sft_v12_summary.json, sft_v13_summary.json; names with a scene row: scenespec/data/train_names_v3u.json (146) and train_names_v12.json")


def rules():
    header = ["date", "experiment", "rule as logged", "numbers", "outcome", "source: section of project_logs/DECISIONS.md"]
    write_table("4_rules_not_met", header, [list(r) for r in RULES_NOT_MET], "project_logs/DECISIONS.md, collected by hand; counts on dev are of the pooled 257 tasks unless a row says otherwise", "Every experiment that did not meet its rule.")
    write_table("4_rules_met", header, [list(r) for r in RULES_MET], "project_logs/DECISIONS.md, collected by hand", "Rules that were met, for comparison.")


def scale_run(scale, pictures):
    c, t, cost = scale["checks"], scale["tasks"], scale["cost"]
    rows = [["Task sentences", t["total"]], ["of which DROID task labels", t["droid_task_labels"]], ["of which generated, new objects", t["generated_new_objects"]], ["Distinct object names", t["distinct_object_names"]],
            ["Tasks with a name not in the training list", t["name_not_in_training_list"]], ["Stage 1 passed: strict JSON and bounds", c["stage1_strict_json_and_bounds"]],
            ["Stage 2 passed: checks without a size reference", c["stage2_checks_without_a_size_reference"]], ["Stage 3 passed: compiles and settles", c["stage3_compiles_and_settles"]],
            ["Verified, all three", c["verified_all_three"]], ["Verified, percent", pct(c["verified_all_three"], c["scenes"])], ["Stage 4 judged (scripted controller)", c["stage4_judged"]], ["Stage 4 passed", c["stage4_passed"]],
            ["Stage 4 no verdict (pen, pencil, straw, chopstick)", c["stage4_no_verdict_pen_pencil_straw_chopstick"]], ["Object size taken from the donors", scale["size_from_donors"]],
            ["DROID: verified of scenes", f'{scale["by_source"]["droid"]["verified"]} of {scale["by_source"]["droid"]["scenes"]}'],
            ["Generated: verified of scenes", f'{scale["by_source"]["generated"]["verified"]} of {scale["by_source"]["generated"]["scenes"]}'],
            ["Training name: verified of scenes", f'{scale["by_name"]["training_name"]["verified"]} of {scale["by_name"]["training_name"]["scenes"]}'],
            ["Other name: verified of scenes", f'{scale["by_name"]["other_name"]["verified"]} of {scale["by_name"]["other_name"]["scenes"]}'],
            ["GPU hours (3 H200 jobs)", cost["gpu_hours"]], ["Dollars, GPU and CPU", cost["dollars"]], ["Dollars per verified scene", cost["dollars_per_verified_scene"]], ["Dollars per stage 4 scene", cost["dollars_per_stage4_scene"]]]
    rows += [[f"Failed check: {k}", v] for k, v in c["failed_by_check"].items()]
    write_table("5_scale_run", ["measure", "value"], rows, "scenespec/results/scenes_at_scale_v0.json (answers by the v11 seed 0 adapter with three fast donors; checks with no size reference)")
    shutil.copy(REPO / "scenespec/media/scenes_v0_montage.jpg", OUT / "5_scale_montage.jpg")
    if not pictures:
        return
    folder = Path(pictures)
    scenes = {r["id"]: r for r in (json.loads(line) for line in (folder / "scenes.jsonl").read_text().splitlines() if line.strip())}
    index = {p["id"]: p for p in load(folder / "pictures.json")["scenes"]}
    (OUT / "5_pictures").mkdir(exist_ok=True)
    rows = []
    for k, key in enumerate(PICTURES, 1):
        s, p = scenes[key], index[key]
        assert s["verified"] and s["stage4"] is True
        Image.open(folder / p["picture"]).convert("RGB").save(OUT / "5_pictures" / f"{k:02d}_{key}.jpg", quality=88)
        rows.append([f"5_pictures/{k:02d}_{key}.jpg", s["task"], s["object_name"], s["source"], "yes" if p["mesh"] else "no (box)", "yes", "yes"])
    write_table("5_pictures", ["file", "task sentence", "object name", "source of the sentence", "real shape drawn (cosmetic)", "verified, stages 1 to 3", "stage 4 passed"], rows,
                "the scale run's files (private dataset repo, folder scenes_v0/: scenes.jsonl, pictures.json, pictures/); the physics and every check use the box")


def general_and_rehearsal(generated):
    g = load(RESULTS / "general_check_v12.json")["models"]
    need = dict(mmlu=800, gsm8k=287, ifeval=165, tool=164)
    row = lambda label, m: [label, m["knowledge_mmlu"][0], m["math_gsm8k"][0], m["instruction_following_ifeval"][0], m["tool_use"][0]]      # noqa: E731
    rows = [row("Base Gemma 4 26B", g["base"]), ["Needed by the rule (tool within 1 point of base, others within 2)", need["mmlu"], need["gsm8k"], need["ifeval"], need["tool"]]] + [row(k, g[k]) for k in ("v11 seed 0", "v12 seed 0", "v12 seed 1")]
    rows.append(["v13 seed 0 and seed 1", "not run", "not run", "not run", "not run"])
    header = ["model", "MMLU of 1,000", "GSM8K of 300", "IFEval of 200", "tool calls of 200"]
    write_table("6_general_checks_gemma", header, rows, "scenespec/results/general_check_v12.json; the bar: scenespec/results/v12_v0.json (general_checks_rule)", "General ability with no scene prompt, exact-match checks.")
    t = load(RESULTS / "trial_second_v2.json")
    m, need = t["general_checks"]["models"], t["rule"]["thresholds_in_counts"]
    names = {"base": "Base Ministral 3 8B", "v1 seed0": "First try, seed 0", "v1 seed1": "First try, seed 1", "v2 seed0": "Retry, seed 0", "v2 seed1": "Retry, seed 1"}
    rows = [[names[k], v["mmlu"], v["gsm8k"], v["ifeval"], v["tool_use"]] for k, v in m.items()]
    rows.insert(1, ["Needed by the rule", need["mmlu"], need["gsm8k"], need["ifeval"], need["tool_use"]])
    write_table("6_general_checks_ministral", header, rows, "scenespec/results/trial_second_v2.json (trial only, not an entry)")
    r = generated["rehearsal"]
    v12r = load(RESULTS / "rehearsal_v12_v0.json")
    dev_f = "194, 203, 214 with three fast donors (project_logs/MODAL_LOG.md, job m_dev_f)"
    rows = [["v11 seed 0, submitted adapter (four donors at the time)", "", r["dev_257"]["submitted"]["alone"], r["dev_257"]["submitted"]["self_splice"], r["dev_257"]["submitted"]["donor_vote"], dev_f],
            [f'v11 seed 0, retrained from the clean branch ({r["clean_branch"]}), job {r["job"]}', r["training_seconds"], r["dev_257"]["retrained"]["alone"], r["dev_257"]["retrained"]["self_splice"], r["dev_257"]["retrained"]["donor_vote"],
             f'full-strength answers identical: {r["answers_identical"]["full_strength"]}; pass or fail changes alone: {r["plain_pass_fail_changes"]}'],
            ["v12 seed 0, submitted adapter, eval command on Modal (job m_v12s0)", 3115.9, 192, 203, 213, "scenespec/results/v12_v0.json"],
            ["v12 seed 0, clean rerun from a fresh clone (job m_clean3)", "", v12r["clean_rerun"]["alone"], v12r["clean_rerun"]["self_splice"], v12r["clean_rerun"]["donor_vote"], "full-strength answers identical: " + v12r["clean_rerun"]["answers_identical"]["greedy"]],
            ["v12 seed 0, retrained from the clean branch (job m_re2)", v12r["retrained"]["training_seconds"], v12r["retrained"]["alone"], v12r["retrained"]["self_splice"], v12r["retrained"]["donor_vote"],
             f'full-strength answers identical: {v12r["retrained"]["answers_identical"]["greedy"]}; pass or fail changes with the donor vote: {v12r["retrained"]["pass_fail_changes"]["donor_vote"]}; scenespec/results/rehearsal_v12_v0.json']]
    v12 = load(RESULTS / "v12_v0.json")
    assert v12["training_seconds"]["seed 0"] == 3115.9 and [v12["passed"][k]["seed 0"]["dev"] for k in ("A: v12 alone", "self-splice", "information: v12 with the fast donors")] == [192, 203, 213]
    write_table("6_retrain_rehearsal", ["run", "training seconds", "dev alone of 257", "dev self-splice", "dev donor vote", "note"], rows,
                "scenespec/results/generated_1000_v0.json (rehearsal block), scenespec/results/v12_v0.json, project_logs/MODAL_LOG.md")


def contamination():
    d = load(RESULTS / "contamination_v1.json")
    t = d["training"]
    rows = [[name, s["tasks"], s["distinct_sentences"], s["exact"], s["near"], s["object_swapped"], s["both_swapped"], s["object_names"], s["object_names_in_training"], s["tasks_with_training_name"]] for name, s in d["sets"].items()]
    write_table("7_contamination", ["set", "tasks", "distinct sentences", "exact", "near duplicate", "object swapped", "both swapped", "object names", "object names in training", "tasks with a training name"], rows,
                f'scenespec/results/contamination_v1.json (scenespec/analysis/contamination.py). Training set {d["training_file"]}: {t["rows"]} rows, {t["scene_rows"]} scene rows, {t["distinct_sentences"]} distinct sentences, '
                f'{t["distinct_sentences_object_masked"]} with the object masked, {t["training_names"]} names with a scene row. Sentences and names only; no model answer and no score. '
                f'Near duplicate: {d["near_duplicate"]}. Object swapped: {d["object_swapped"]}.')


def usage():
    p = load(RESULTS / "platform_usage_v0.json")
    units = lambda u: "; ".join(f"{k.replace('_', ' ')} {v}" for k, v in u.items() if k != "basis" and not isinstance(v, (dict, list)))      # noqa: E731
    rows = [[name, v["what"], units(v["units"]), v["dollars_total"], v["dollars_basis"]] for name, v in p["platforms"].items()]
    write_table("8_platform_usage", ["platform", "used for", "units", "dollars", "basis of the dollars"], rows, f'scenespec/results/platform_usage_v0.json, covers work through {p["covers_through"]}')


def commands():
    text = (REPO / "competition/submission.yaml").read_text()
    field = lambda key: next(line.split('"')[1] for line in text.splitlines() if line.strip().startswith(key + ":"))      # noqa: E731
    train, evaluate = field("command"), field("eval_command")
    adapter = evaluate.split("--adapter ")[1].split()[0]
    block = lambda label, command: f"{label}\n\n```bash\n{command}\n```\n"      # noqa: E731
    (OUT / "9_commands.md").write_text("\n".join([
        "# Commands", "",
        block("Train (run.command, one H200, about 52 minutes; prints the adapter folder)", train),
        block("Eval on the test set (finetune.eval_command; the last line printed is the judged score)", evaluate),
        block("Eval of base Gemma (the same command with no adapter)", evaluate.split(" --adapter")[0]),
        block("Generate fresh items (no network, no model; a new seed gives new items)", "python -m scenespec.make_items --n 1000 --seed <seed> --out items.jsonl --sizes_out items_sizes.json"),
        block("Eval on fresh items", f"python -m scenespec.eval --data items.jsonl --sizes items_sizes.json --seed 0 --bootstrap_mujoco --adapter {adapter} --self_splice --donor_vote"),
        block("One hand-written task", 'python -m scenespec.make_items --sentence "put the stapler in the box" --out one.jsonl --sizes_out one_sizes.json'),
        block("Eval on dev", f"python -m scenespec.eval --data scenespec/data/dev_v0_plus_dev2_v0.jsonl --sizes scenespec/data/sizes_v3_names_reviewed.json --seed 0 --bootstrap_mujoco --adapter {adapter} --self_splice --donor_vote"),
        block("Fetch the training set by hand (the training command does it itself)", "python -m scenespec.large_files --fetch sft_v12"),
        block("Rebuild the training set rows (CPU)", "python -m scenespec.build_training_set_v12 rows --answers <base answers to replay_prompts_v12.jsonl>"),
        block("Contamination table", "PYTHONPATH=. python -m scenespec.analysis.contamination --out scenespec/results/contamination_v1.json"),
        block("Rebuild this folder", "python -m scenespec.analysis.writeup_material --pictures <scale run folder>"),
        "Source: competition/submission.yaml (run.command, finetune.eval_command), competition/SUBMISSION.md, module docstrings.", ""]))


def index():
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "INDEX.md")
    what = {"1_": "Base Gemma against ours on dev, set A and both sets of 1,000 generated items (chart, data)", "2_": "Leaderboard with cost per scene (table, chart)", "3_": "Data story: rows of each kind in v11, v12 and v13",
            "4_rules_not_met": "Every experiment that did not meet its rule", "4_rules_met": "Rules that were met", "5_scale_run": "Scale run numbers", "5_scale_montage": "Scale run montage", "5_pictures": "12 verified scenes that pass stage 4",
            "6_general_checks_gemma": "General checks, Gemma", "6_general_checks_ministral": "General checks, Ministral (trial only)", "6_retrain_rehearsal": "Retrain rehearsal and clean reruns", "7_": "Contamination table with its definitions",
            "8_": "Platform usage", "9_": "Every command: train, eval, generate fresh items"}
    label = lambda p: next((v for k, v in what.items() if str(p.relative_to(OUT)).startswith(k)), "added by its own script (see the list at the end)")      # noqa: E731
    lines = ["# Writeup material (data only)", "", "Rebuilt by `python -m scenespec.analysis.writeup_material`. Each table names its source under it. Cells marked `pending` wait for a running job.", "",
             "| File | What | Bytes |", "|---|---|---|"] + [f"| `{p.relative_to(OUT)}` | {label(p)} | {p.stat().st_size} |" for p in files]
    (OUT / "INDEX.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pictures", default="", help="the scale run's folder (pictures.json, pictures/, scenes.jsonl); without it the 12 pictures are left as they are")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    v12, confirm, board, scale, generated = (load(RESULTS / f"{n}.json") for n in ("v12_v0", "confirm_v12_v0", "leaderboard_v2", "scenes_at_scale_v0", "generated_1000_v0"))
    chart_base_vs_ours(v12, confirm, board)
    leaderboard(v12, board, scale)
    data_story()
    rules()
    scale_run(scale, args.pictures)
    general_and_rehearsal(generated)
    contamination()
    usage()
    commands()
    index()
    print(json.dumps(dict(folder=str(OUT.relative_to(REPO)), files=sum(p.is_file() for p in OUT.rglob("*")), bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()))))


if __name__ == "__main__":
    main()
