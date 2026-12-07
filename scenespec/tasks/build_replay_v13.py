"""More replay prompts for training set v13, drawn the same way as those of v11 and v12 (build_general_sets.py, build_replay_v12.py) from the same
public sets, with no prompt of the v11 or v12 replay rows or of a general-check set. No model is run.

    python -m scenespec.tasks.build_replay_v13        (needs `datasets`; reads the public sets from the Hub)
"""
import json
import random

from datasets import load_dataset

from scenespec.tasks.build_general_sets import DATA, FORMATS, first_call, functions

SEED = 20261207
EXTRA = dict(tool=700, instruction=300, format=400, math=700)


def main():
    rows = lambda name: [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]      # noqa: E731
    used = {r["prompt"] for name in ("replay_prompts_v11.jsonl", "replay_prompts_v12.jsonl", "general_check_v2.jsonl", "regression_prompts_v1.jsonl") for r in rows(name)}
    earlier = rows("replay_prompts_v11.jsonl") + rows("replay_prompts_v12.jsonl")
    used_instructions = {r["prompt"] for r in earlier if r["kind"] == "instruction"}
    rng, out = random.Random(SEED), []
    calls, seen = [], set(used)
    for i, r in enumerate(load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)):
        if i >= 40000:
            break
        tools, call = functions(r["system"]), first_call(r["chat"])
        if tools and call and call[1]["name"] in {t["function"]["name"] for t in tools} and isinstance(call[1]["arguments"], dict) and call[0] not in seen:
            seen.add(call[0])
            calls.append(dict(source_row=i, prompt=call[0], tools=tools))
    out += [dict(id=f"replay13_tool_{c['source_row']}", kind="tool", prompt=c["prompt"], tools=c["tools"]) for c in rng.sample(calls, EXTRA["tool"])]
    formatted = lambda text: any(text.endswith(" " + f) for f in FORMATS)      # noqa: E731
    base_of = lambda text: next((text[: -len(f) - 1] for f in FORMATS if text.endswith(" " + f)), text)      # noqa: E731
    taken = used_instructions | {base_of(r["prompt"]) for r in earlier if r["kind"] == "format" and formatted(r["prompt"])}
    alpaca = [r for r in load_dataset("tatsu-lab/alpaca", split="train") if not r["input"].strip() and 20 <= len(r["instruction"]) <= 300 and r["instruction"].strip() not in taken and r["instruction"].strip() not in used]
    alpaca = rng.sample(alpaca, EXTRA["instruction"] + EXTRA["format"])
    out += [dict(id=f"replay13_inst_{k}", kind="instruction", prompt=r["instruction"].strip()) for k, r in enumerate(alpaca[: EXTRA["instruction"]])]
    out += [dict(id=f"replay13_format_{k}", kind="format", prompt=f"{r['instruction'].strip()} {FORMATS[k % len(FORMATS)]}") for k, r in enumerate(alpaca[EXTRA["instruction"]:])]
    gsm = [r["question"].strip() for r in load_dataset("openai/gsm8k", "main", split="train")]
    free = [i for i, q in enumerate(gsm) if q not in used]
    out += [dict(id=f"replay13_math_{i}", kind="math", prompt=gsm[i]) for i in sorted(rng.sample(free, EXTRA["math"]))]
    assert len({r["id"] for r in out}) == len(out) == sum(EXTRA.values()) and not {r["prompt"] for r in out} & used
    (DATA / "replay_prompts_v13.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    print(json.dumps(dict(prompts=len(out), by_kind=EXTRA, shared_with_v11_or_v12_replay_or_a_check_set=0, seed=SEED)))


if __name__ == "__main__":
    main()
