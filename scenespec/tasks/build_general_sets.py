"""Prompts for the wider general-ability check and for the replay rows of training set v11. No model is run.

Check (`general_check_v2.jsonl`, added to the MMLU 1,000 and GSM8K 300 of regression_prompts_v1.jsonl):
  200 IFEval prompts (google/IFEval), scored with the benchmark's own checkers;
  200 function-calling prompts (glaiveai/glaive-function-calling-v2): the first user turn of a conversation whose
  first reply is a function call; scored by exact match on the function name and the arguments.
Replay prompts (`replay_prompts_v11.jsonl`, about 1,200, none from a check set):
  400 general instructions (tatsu-lab/alpaca, rows with no input), 300 math questions (openai/gsm8k, train split),
  300 function-calling prompts (the same public set, rows not in the check), 200 format-following prompts (other
  alpaca instructions, each with one format constraint from FORMATS appended).
The tools of a row are the functions its conversation declares, in the OpenAI schema; the model sees them through
its own chat template.

    python scenespec/tasks/build_general_sets.py        (needs `datasets`; reads the public sets from the Hub)
"""
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

DATA = Path(__file__).parents[1] / "data"
SEED = 20261204
FORMATS = ("Answer in exactly three bullet points.", "Answer in fewer than 50 words.", "Write your whole answer in lowercase letters.",
           'Answer as one JSON object with the keys "answer" and "reason" and nothing else.', "Answer in exactly two paragraphs separated by a blank line.",
           'Start your answer with the word "Certainly".', "Do not use any commas in your answer.", 'End your answer with the sentence "Is there anything else I can help with?"',
           "Give your answer as a numbered list of exactly five items.", "Wrap your entire answer in double quotation marks.", "Write at least 120 words.",
           "Begin with a title wrapped in double angular brackets, such as <<title>>.")


def functions(system):
    """The function declarations of a glaive system prompt, as OpenAI tool entries; None when unreadable."""
    start, out, decoder = system.find("{"), [], json.JSONDecoder()
    if start < 0:
        return None
    text = system[start:]
    while text.strip():
        try:
            item, end = decoder.raw_decode(text.lstrip())
        except ValueError:
            return None
        if not isinstance(item, dict) or "name" not in item or not isinstance(item.get("parameters"), dict):
            return None
        out.append({"type": "function", "function": {"name": item["name"], "description": item.get("description", ""), "parameters": item["parameters"]}})
        text = text.lstrip()[end:]
    return out or None


def first_call(chat):
    """(user text, {name, arguments}) when the conversation opens with one user turn answered by a function call."""
    found = re.match(r"\s*USER:((?:(?!ASSISTANT:).)*?)\n+ASSISTANT:\s*<functioncall>\s*(\{.*?\})\s*<\|endoftext\|>", chat, re.S)
    if not found:
        return None
    user, call = found.group(1).strip(), found.group(2)
    name, arguments = re.search(r'"name":\s*"([^"]+)"', call), re.search(r'"arguments":\s*\'(.*)\'\s*\}$', call, re.S)
    try:
        return user, dict(name=name.group(1), arguments=json.loads(arguments.group(1)))
    except (AttributeError, ValueError):
        return None


def main():
    rng = random.Random(SEED)
    ifeval = list(load_dataset("google/IFEval", split="train"))
    check = [dict(id=f"ifeval_{r['key']}", kind="ifeval", prompt=r["prompt"], key=r["key"], instruction_id_list=r["instruction_id_list"], kwargs=r["kwargs"]) for r in sorted(rng.sample(ifeval, 200), key=lambda r: r["key"])]
    calls = []
    for i, r in enumerate(load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)):
        if i >= 20000:
            break
        tools, call = functions(r["system"]), first_call(r["chat"])
        if tools and call and call[1]["name"] in {t["function"]["name"] for t in tools} and isinstance(call[1]["arguments"], dict):
            calls.append(dict(source_row=i, prompt=call[0], tools=tools, gold=call[1]))
    seen, unique = set(), []
    for c in calls:          # one row per user text, so the check and the replay rows share no prompt
        if c["prompt"] not in seen:
            seen.add(c["prompt"])
            unique.append(c)
    picked = rng.sample(unique, 500)
    check += [dict(id=f"tool_{c['source_row']}", kind="tool", **c) for c in picked[:200]]
    replay = [dict(id=f"replay_tool_{c['source_row']}", kind="tool", prompt=c["prompt"], tools=c["tools"]) for c in picked[200:]]
    alpaca = [r for r in load_dataset("tatsu-lab/alpaca", split="train") if not r["input"].strip() and 20 <= len(r["instruction"]) <= 300]
    alpaca = rng.sample(alpaca, 600)
    replay += [dict(id=f"replay_inst_{k}", kind="instruction", prompt=r["instruction"].strip()) for k, r in enumerate(alpaca[:400])]
    replay += [dict(id=f"replay_format_{k}", kind="format", prompt=f"{r['instruction'].strip()} {FORMATS[k % len(FORMATS)]}") for k, r in enumerate(alpaca[400:])]
    gsm = list(load_dataset("openai/gsm8k", "main", split="train"))
    replay += [dict(id=f"replay_math_{i}", kind="math", prompt=gsm[i]["question"].strip()) for i in sorted(rng.sample(range(len(gsm)), 300))]
    assert len({r["id"] for r in check}) == 400 and len({r["id"] for r in replay}) == 1200
    assert not {r["prompt"] for r in check} & {r["prompt"] for r in replay}
    (DATA / "general_check_v2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in check))
    (DATA / "replay_prompts_v11.jsonl").write_text("".join(json.dumps(r) + "\n" for r in replay))
    print(len(check), "check rows;", len(replay), "replay rows;", len(unique), "distinct function-calling prompts read; seed", SEED)


if __name__ == "__main__":
    main()
