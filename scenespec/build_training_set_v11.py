"""Training set v11: the v3u rows plus replay rows with no scene content. A replay row is a public prompt
(scenespec/tasks/build_general_sets.py) with base Gemma's own greedy answer to it, so training on it asks the adapter
to leave the base model's general behaviour where it is. CPU only; no model is run here.

A replay answer is dropped when it was cut at the token limit, is empty, looks like a scene spec, or holds a tool
call that cannot be read. A tool call is stored as the assistant turn's `tool_calls` (arguments as JSON text) and the
row's function declarations as JSON text in the `tools` column, which the trainer reads through `tools_field`.
Every message carries the same keys and the tool-call rows are written first, so the file loads with one schema.

    python -m scenespec.build_training_set_v11 --answers <base answers to replay_prompts_v11.jsonl> [--token_limit 512]
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from scenespec.analysis.general_check import tool_calls
from scenespec.large_files import ensure

DATA = Path(__file__).parent / "data"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--token_limit", type=int, default=512)
    args = ap.parse_args()
    answers = json.loads(Path(args.answers).read_text())["outputs"]
    prompts = [json.loads(line) for line in (DATA / "replay_prompts_v11.jsonl").read_text().splitlines() if line.strip()]
    scene = [dict(prompt=[dict(m, tool_calls=None) for m in json.loads(line)["prompt"]], tools=None) for line in ensure(DATA / "sft_v3u.jsonl").read_text().splitlines() if line.strip()]
    rows, scene_rows, kept, dropped, with_call = [], len(scene), collections.Counter(), collections.Counter(), 0
    for p in prompts:
        a = answers.get(p["id"])
        calls = tool_calls(a.get("raw", "")) if a and p.get("tools") else []
        reason = ("no answer" if a is None else "cut at the token limit" if a.get("new_tokens", 0) >= args.token_limit else "tool call unreadable" if any(c[1] is None for c in calls)
                  else "empty" if not calls and not a["greedy"].strip() else "looks like a scene spec" if '"size_m"' in a["greedy"] else None)
        if reason:
            dropped[f"{p['kind']}: {reason}"] += 1
            continue
        if calls:
            reply = dict(role="assistant", content="", tool_calls=[dict(type="function", function=dict(name=name, arguments=json.dumps(arguments))) for name, arguments in calls])
            with_call += 1
        else:
            reply = dict(role="assistant", content=a["greedy"].strip(), tool_calls=None)
        rows.append(dict(prompt=[dict(role="user", content=p["prompt"], tool_calls=None), reply], tools=json.dumps(p["tools"]) if p.get("tools") else None))
        kept[p["kind"]] += 1
    # rows with a tool call come first, so a loader that reads the column types from the head of the file sees them
    rows = sorted(rows, key=lambda r: r["prompt"][1]["tool_calls"] is None) + scene
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (DATA / "sft_v11.jsonl").write_text(text)
    summary = dict(rows=len(rows), scene_rows=scene_rows, replay_rows=sum(kept.values()), replay_by_kind=dict(kept), replay_rows_with_a_tool_call=with_call, dropped=dict(dropped), token_limit=args.token_limit,
                   answers=args.answers, sha256=hashlib.sha256(text.encode()).hexdigest())
    (DATA / "sft_v11_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
