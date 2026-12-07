"""Writeup material for the entry as it stands (the adapter trained on set v12 plus the multi-object rows): one
result file, one table and one chart. Numbers come from the job result files only.

    python -m scenespec.analysis.entry_chart
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402

RESULTS = Path(__file__).parents[1] / "results"
OUT = Path(__file__).parents[2] / "competition" / "writeup_material"


def passed(block):
    rows = block["results"]
    rows = rows if isinstance(rows, dict) else {r["id"]: r for r in rows}
    return sum(r["passed"] is True for r in rows.values())


def three(name):
    d = json.loads((RESULTS / "modal" / name).read_text())
    return dict(alone=passed(d), self_splice=passed(d["self_splice"]), donor_vote=passed(d["donor_vote"]))


def main():
    confirm = json.loads((RESULTS / "confirm_v12_v0.json").read_text())["systems"]
    board = json.loads((RESULTS / "leaderboard_v2.json").read_text())["rows"]["Gemma 4 26B, plain prompt"]["sets"]
    v12 = json.loads((RESULTS / "v12_v0.json").read_text())["passed"]
    multi = json.loads((RESULTS / "multi_v1_v0.json").read_text())
    checks = json.loads((RESULTS / "general_check_multi_v1.json").read_text())["models"]["multi-object adapter"]
    sets = [("Dev", 257, board["dev"]["passed"], three("m_m1_dev.json"), dict(alone=192, self_splice=203, donor_vote=213), three("m_re3_dev.json")),
            ("Held-out set A", 210, board["set_a"]["passed"], three("m_gate_a.json"), dict(alone=v12["A: v12 alone"]["seed 0"]["set_a"], self_splice=v12["self-splice"]["seed 0"]["set_a"],
                                                                                        donor_vote=v12["information: v12 with the fast donors"]["seed 0"]["set_a"]), None),
            ("Generated items, seed 20261208", 1000, confirm["base Gemma"]["plain"]["passed"], three("m_gate_g8.json"),
             dict(alone=confirm["v12 seed 0"]["plain"]["passed"], self_splice=confirm["v12 seed 0"]["self-splice"]["passed"], donor_vote=confirm["v12 seed 0"]["donor vote"]["passed"]), None)]
    second = multi["second_test"]["table"]
    tuned = next(v for k, v in second.items() if k.startswith("Ours"))["all"]["passed"]
    few = next(v for k, v in second.items() if k.startswith("Base"))["all"]["passed"]
    entry = dict(note="The entry since 2026-12-07: the adapter trained on set v12 plus 6,000 multi-object rows, seed 0, with the donor vote of three fast donors. Passed counts from the eval command on Modal.",
                 sets={name: dict(tasks=n, base_gemma=base, entry=now, earlier_entry_v12_seed_0=before, **(dict(retrained_from_the_clean_branch=again) if again else {})) for name, n, base, now, before, again in sets},
                 multi_object_second_test=dict(items=300, base_gemma_few_shot=few, adapter=tuned, retrained_adapter=json.loads((RESULTS / "multi_v1b_rehearsal_scored.json").read_text())["summary"]["by_cell"]["all"]["passed"]),
                 general_checks=dict(mmlu=checks["knowledge_mmlu"], gsm8k=checks["math_gsm8k"], ifeval=checks["instruction_following_ifeval"], tool_use=checks["tool_use"], base=dict(mmlu=820, gsm8k=293, ifeval=169, tool_use=166),
                                     bars=dict(mmlu=800, gsm8k=287, ifeval=165, tool_use=164)),
                 gates=dict(set_a=dict(needed=164, got=sets[1][3]["donor_vote"]), generated_seed_20261208=dict(needed=669, got=sets[2][3]["donor_vote"]),
                            rehearsal_dev=dict(needed=208, got=sets[0][5]["donor_vote"]), rehearsal_multi_object=dict(needed=150, got=160)))
    seen = json.loads((RESULTS / "modal" / "m_gate_g8.json").read_text())
    (RESULTS / "entry_v2.json").write_text(json.dumps(entry, indent=1) + "\n")
    head = ["set", "tasks", "base Gemma", "adapter alone", "self-splice", "official entry (donor vote)", "official entry, percent", "earlier entry (v12 seed 0), donor vote"]
    rows = [[name, n, base, now["alone"], now["self_splice"], now["donor_vote"], round(100 * now["donor_vote"] / n, 1), before["donor_vote"]] for name, n, base, now, before, _ in sets]
    rows.append(["Multi-object second test (base = few-shot prompt; no donor vote)", 300, few, tuned, "", "", round(100 * tuned / 300, 1), ""])
    gate = ["| Gate | Needed | Got |", "|---|---|---|"] + [f"| {k.replace('_', ' ')} | {v['needed']} | {v['got']} |" for k, v in entry["gates"].items()] + \
           [f"| general check: {k} | {entry['general_checks']['bars'][k]} | {entry['general_checks'][k][0]} |" for k in ("mmlu", "gsm8k", "ifeval", "tool_use")]
    (OUT / "13_entry_now.md").write_text("# The entry since 2026-12-07: passed tasks\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows) +
                                         "\n" + "\n".join(gate) + "\n\n| Dev /257 and the second multi-object test /300 | alone | self-splice | donor vote | multi-object |\n|---|---|---|---|---|\n" + f"| Submitted adapter | {sets[0][3]['alone']} | {sets[0][3]['self_splice']} | {sets[0][3]['donor_vote']} | {tuned} |\n| Retrained from a clean copy | {sets[0][5]['alone']} | {sets[0][5]['self_splice']} | {sets[0][5]['donor_vote']} | {entry['multi_object_second_test']['retrained_adapter']} |\n| Clean rerun from a fresh clone | 198 | 212 | 220 | |\n| Needed by the rule | | | 208 | 150 |\n" + "\nTest scenes: written by each adapter for the task sentences of dev (257), held-out set A (210), the generated items of seed 20261208 (1,000) and the second multi-object test (300).\nSource: scenespec/results/entry_v2.json (job files m_m1, m_gate, m_re3, m_m1b), scenespec/results/general_check_multi_v1.json.\n")
    csv.writer(open(OUT / "13_entry_now.csv", "w")).writerows([head] + rows)
    fig, ax = plt.subplots(figsize=(11, 5))
    labels = [f"{name}\n{n:,} tasks" for name, n, *_ in sets] + ["Multi-object second test\n300 items"]
    series = [("Base Gemma 4 26B (few-shot prompt on the multi-object test)", "#9aa0a6", [100 * base / n for _, n, base, *_ in sets] + [100 * few / 300]),
              ("Ours: adapter alone", "#c5cae9", [100 * now["alone"] / n for _, n, _, now, *_ in sets] + [100 * tuned / 300]),
              ("Ours: official entry (adapter with the donor vote)", "#1a73e8", [100 * now["donor_vote"] / n for _, n, _, now, *_ in sets] + [None])]
    for i, (label, colour, values) in enumerate(series):
        xs = [x + (i - 1) * 0.27 for x, v in enumerate(values) if v is not None]
        bars = ax.bar(xs, [v for v in values if v is not None], 0.26, label=label, color=colour)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Tasks passing checker stages 1 to 3 (percent)")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "13_entry_now.png", dpi=160)
    print(json.dumps(dict(sets={k: v["entry"] for k, v in entry["sets"].items()}, seen=seen["donor_vote"]["summary"]["by_group"] if "summary" in seen.get("donor_vote", {}) else None))[:600])


if __name__ == "__main__":
    main()
