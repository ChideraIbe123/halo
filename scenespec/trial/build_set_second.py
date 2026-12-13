"""TRIAL ONLY: the second model's training set: the v3u scene rows plus replay rows, the public prompts of
scenespec/data/replay_prompts_v11.jsonl with base Ministral's own greedy answers. The limits and filters of
scenespec/build_training_set_v11.py: an answer is dropped when it was cut at the token limit, is empty, looks
like a scene spec, or holds a tool call that cannot be read. CPU only.

    python -m scenespec.trial.build_set_second --answers <base answers to the replay prompts> --out scenespec/trial/data/sft_second_v1.jsonl
"""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

from scenespec.large_files import ensure

DATA = Path(__file__).parents[1] / "data"


def tool_calls(raw):
    """[(name, arguments)] for every call in a raw Ministral answer ([TOOL_CALLS]name[ARGS]{json}); a call whose
    arguments are not JSON is (name, None)."""
    out = []
    for name, body in re.findall(r"\[TOOL_CALLS\]([^\[\]\s]+)\[ARGS\](.*?)(?=\[TOOL_CALLS\]|</s>|$)", raw or "", re.S):
        try:
            arguments = json.loads(body)
        except ValueError:
            arguments = None
        out.append((name, arguments if isinstance(arguments, dict) else None))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True, help="base answers to the replay prompts; several files, comma separated")
    ap.add_argument("--prompts", default=str(DATA / "replay_prompts_v11.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--token_limit", type=int, default=512)
    args = ap.parse_args()
    answers = {}
    for file in args.answers.split(","):
        answers.update(json.loads(Path(file).read_text())["outputs"])
    prompts = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    scene = [dict(prompt=[dict(m, tool_calls=None) for m in json.loads(line)["prompt"]], tools=None) for line in ensure(DATA / "sft_v3u.jsonl").read_text().splitlines() if line.strip()]
    rows, kept, dropped, with_call = [], collections.Counter(), collections.Counter(), 0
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
    rows = sorted(rows, key=lambda r: r["prompt"][1]["tool_calls"] is None) + scene          # tool-call rows first, so the loader sees the column types
    text = "".join(json.dumps(r) + "\n" for r in rows)
    Path(args.out).write_text(text)
    summary = dict(rows=len(rows), scene_rows=len(scene), replay_rows=sum(kept.values()), replay_by_kind=dict(kept), replay_rows_with_a_tool_call=with_call, dropped=dict(dropped), token_limit=args.token_limit,
                   answers=args.answers, prompts=args.prompts, sha256=hashlib.sha256(text.encode()).hexdigest())
    Path(args.out).with_name(Path(args.out).stem + "_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
