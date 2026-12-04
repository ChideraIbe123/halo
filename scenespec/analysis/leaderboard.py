"""Report-only, CPU only: every model with saved answers on the 257 dev tasks in one table. Stages 1 to 3.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.leaderboard --out scenespec/results/leaderboard_dev_v0.json
"""
import argparse
import json
import os
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.variants import DATA, RESULTS, score

# label: (answer files, or "picks file::key"), dollars per scene or None, how the cost was counted
ENTRIES = {
    "Gemma 4 26B, plain prompt": (["hf/o_base.json"], 0.0021, "one h200 pass of 257 tasks, 388 s at 5 dollars an hour (job eval-ab)"),
    "Gemma 4 26B, few-shot v0": (["gemma_base_fewshot_dev_v0_outputs.json", "gemma_base_fewshot_v0_dev2_v0_outputs.json"], None, "not timed on its own"),
    "gpt-6.2-astra xhigh, plain prompt": (["frontier_astra_plain_dev_outputs.json"], 3.08 / 257, "3.08 dollars by token count for 257 tasks"),
    "gpt-6.2-astra xhigh, few-shot v1": (["frontier_astra_fewshot_v1_dev_outputs.json"], 10.55 / 257, "10.55 dollars by token count for 257 tasks"),
    "grok-4.7, plain prompt": (["frontier_grok_plain_dev_outputs.json"], 6.01 / 257, "6.01 dollars by token count for 257 tasks, reasoning tokens billed as output"),
    "grok-4.7, few-shot v0": (["frontier_grok_fewshot_v0_dev_outputs.json"], 3.14 / 257, "3.14 dollars by token count for 257 tasks"),
    "grok-4.7, few-shot v1": (["frontier_grok_fewshot_v1_dev_outputs.json"], 3.23 / 257, "3.23 dollars by token count for 257 tasks"),
    "Ours: v3u with the donor vote, live run": ("donor_vote_live_picks.json::live donor vote", 0.012, "2,228 s at 5 dollars an hour for 257 tasks (job eval-ai)"),
    "Ours: v3u adapter alone": (["hf/d_dev.json"], 0.0021, "one h200 pass of 257 tasks, 388 s at 5 dollars an hour (job eval-ab)"),
    "Ours: v3u with the self-splice (official entry)": ("self_splice_v3u_picks.json::v3u, rule version: splice with chain", 0.0035, "654 s at 5 dollars an hour for 257 tasks (job eval-aa)"),
    "Ours: three-way size vote (extra system result)": ("size_vote_v0_picks.json::C", None, "not timed on its own"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    ap.add_argument("--add", nargs="*", default=[], help="label=picks file::key, scored too")
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [json.loads(line) for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    entries = dict(ENTRIES, **{a.split("=")[0]: (a.split("=")[1], None, "") for a in args.add})
    out = {}
    for label, (source, cost, how) in entries.items():
        if isinstance(source, str):
            path, _, key = source.partition("::")
            answers = json.loads((RESULTS / path).read_text())[key]
        else:
            answers = {k: v["greedy"] for name in source for k, v in json.loads((RESULTS / name).read_text())["outputs"].items()}
        missing = [t["id"] for t in tasks if t["id"] not in answers]
        rows = score([t for t in tasks if t["id"] in answers], {k: dict(greedy=v, sampled=[]) for k, v in answers.items()}, sizes, args.menagerie)
        unseen = [r for r in rows.values() if r["group"] == "unseen_object"]
        out[label] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows), missing=len(missing), unseen_tasks=len(unseen), unseen_size_in_range=sum(split(r)[0] for r in unseen),
                          dollars_per_scene=round(cost, 4) if cost else None, cost_basis=how)
        print(label, "|", out[label])
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
