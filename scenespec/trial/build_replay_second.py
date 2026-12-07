"""TRIAL ONLY: three times as many replay prompts for the second model, from the same public sources and drawn the
same way as scenespec/data/replay_prompts_v11.jsonl (scenespec/tasks/build_general_sets.py). The first 1,200 are
that file's prompts; 2,400 more are drawn from what its draw left over, with the same shares per kind. None is a
prompt of a general-check set. No model is run.

    python -m scenespec.trial.build_replay_second        (needs `datasets`; reads the public sets from the Hub)
"""
import json
import random
from pathlib import Path

from datasets import load_dataset

from scenespec.tasks.build_general_sets import DATA, FORMATS, SEED, first_call, functions

OUT = Path(__file__).parent / "data" / "replay_prompts_second_v2.jsonl"
MORE_SEED, GLAIVE_ROWS = 20261207, 60000


def main():
    old = [json.loads(line) for line in (DATA / "replay_prompts_v11.jsonl").read_text().splitlines() if line.strip()]
    check = {json.loads(line)["prompt"] for file in ("general_check_v2.jsonl", "regression_prompts_v1.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()}
    taken, rng = {r["prompt"] for r in old} | check, random.Random(MORE_SEED)
    calls, seen = [], set()
    for i, r in enumerate(load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)):
        if i >= GLAIVE_ROWS:
            break
        tools, call = functions(r["system"]), first_call(r["chat"])
        if tools and call and call[1]["name"] in {t["function"]["name"] for t in tools} and isinstance(call[1]["arguments"], dict) and call[0] not in seen and call[0] not in taken:
            seen.add(call[0])
            calls.append(dict(id=f"replay_tool_{i}", kind="tool", prompt=call[0], tools=tools))
    new = rng.sample(calls, 600)
    alpaca = [r for r in load_dataset("tatsu-lab/alpaca", split="train") if not r["input"].strip() and 20 <= len(r["instruction"]) <= 300]
    used = {r["prompt"] for r in old if r["kind"] == "instruction"} | {r["prompt"].rsplit(" ", len(f.split()))[0] for r in old if r["kind"] == "format" for f in FORMATS if r["prompt"].endswith(" " + f)}
    alpaca = rng.sample([r for r in alpaca if r["instruction"].strip() not in used and r["instruction"].strip() not in check], 1200)
    new += [dict(id=f"replay_inst_{400 + k}", kind="instruction", prompt=r["instruction"].strip()) for k, r in enumerate(alpaca[:800])]
    new += [dict(id=f"replay_format_{200 + k}", kind="format", prompt=f"{r['instruction'].strip()} {FORMATS[k % len(FORMATS)]}") for k, r in enumerate(alpaca[800:])]
    gsm = list(load_dataset("openai/gsm8k", "main", split="train"))
    free = [i for i in range(len(gsm)) if gsm[i]["question"].strip() not in taken]
    new += [dict(id=f"replay_math_{i}", kind="math", prompt=gsm[i]["question"].strip()) for i in sorted(rng.sample(free, 600))]
    rows = old + new
    assert len({r["id"] for r in rows}) == len({r["prompt"] for r in rows}) == 3600 and not {r["prompt"] for r in rows} & check
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    OUT.with_name(OUT.stem + "_new.jsonl").write_text("".join(json.dumps(r) + "\n" for r in new))
    print(json.dumps(dict(rows=len(rows), new=len(new), by_kind={k: sum(r["kind"] == k for r in rows) for k in ("tool", "instruction", "format", "math")}, seeds=[SEED, MORE_SEED], distinct_tool_prompts_left=len(calls))))


if __name__ == "__main__":
    main()
