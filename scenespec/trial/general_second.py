"""TRIAL ONLY: the four general-ability checks for the second model, from saved answers, with the scorers of
scenespec/analysis/general_check.py. Only the reading of a tool call differs: this model writes
[TOOL_CALLS]name[ARGS]{json}. The IFEval checker files must be on PYTHONPATH.

    python -m scenespec.trial.general_second --model "label|<MMLU and GSM8K answers>|<IFEval and tool answers>" [...] --out <result.json>
"""
import argparse
import json
from pathlib import Path

from scenespec.analysis.general_check import DATA, closed_correct, ifeval_followed
from scenespec.trial.build_set_second import tool_calls


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = lambda name: [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]      # noqa: E731
    closed, wide = [r for r in rows("regression_prompts_v1.jsonl") if r["kind"] in ("mmlu", "gsm8k")], rows("general_check_v2.jsonl")
    out = {}
    for item in args.model:
        label, closed_file, wide_file = item.split("|")
        a, b = (json.loads(Path(f).read_text())["outputs"] for f in (closed_file, wide_file))
        flags = {r["id"]: closed_correct(r, a[r["id"]]["greedy"]) for r in closed}
        followed = {r["id"]: ifeval_followed(r, b[r["id"]]["greedy"]) for r in wide if r["kind"] == "ifeval"}
        flags.update({k: all(v) for k, v in followed.items()})
        calls = {r["id"]: tool_calls(b[r["id"]].get("raw", "")) for r in wide if r["kind"] == "tool"}
        flags.update({r["id"]: len(calls[r["id"]]) == 1 and calls[r["id"]][0] == (r["gold"]["name"], r["gold"]["arguments"]) for r in wide if r["kind"] == "tool"})
        count = lambda kind: (sum(flags[r["id"]] for r in closed + wide if r["kind"] == kind), sum(r["kind"] == kind for r in closed + wide))      # noqa: E731,B023
        out[label] = dict(knowledge_mmlu=count("mmlu"), math_gsm8k=count("gsm8k"), instruction_following_ifeval=count("ifeval"), tool_use=count("tool"),
                          tool_detail=dict(made_one_call=sum(len(c) == 1 for c in calls.values()), right_function=sum(len(c) == 1 and c[0][0] == r["gold"]["name"] for r in wide if r["kind"] == "tool" for c in [calls[r["id"]]])),
                          cut_at_token_limit=sum(v.get("new_tokens", 0) >= 1200 for v in list(a.values()) + list(b.values())), answers_that_are_scene_specs=sum('"size_m"' in v["greedy"] for v in list(a.values()) + list(b.values())))
    Path(args.out).write_text(json.dumps(dict(note="Trial only. Exact-match checks; no grader model.", models=out), indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
