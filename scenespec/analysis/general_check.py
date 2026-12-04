"""Report-only: the four general-ability checks for one or more models, from saved answers. No scene content.

  knowledge   MMLU, 1,000 test questions, exact match on the letter (regression_prompts_v1.jsonl)
  math        GSM8K, 300 test questions, exact match on the final number (the same file)
  instruction following   200 IFEval prompts, the benchmark's own strict checkers: a prompt counts when every one of
              its instructions is followed (general_check_v2.jsonl). The checkers are lm_eval's three ifeval files
              (instructions.py, instructions_registry.py, instructions_util.py) in a folder on PYTHONPATH.
  tool use    200 function-calling prompts; the answer must be one call in the model's own tool format whose
              function name and arguments equal the reference exactly (the same file)

    python -m scenespec.analysis.general_check --model "label|<MMLU and GSM8K answers>|<IFEval and tool answers>" [...] --out <result.json>
"""
import argparse
import json
import re
from pathlib import Path

DATA = Path(__file__).parents[1] / "data"
QUOTE = '<|"|>'


def closed_correct(row, text):
    """Exact match for an MMLU or GSM8K row, as in scenespec/analysis/regression_check.py."""
    if row["kind"] == "mmlu":
        found = re.search(r"\b([ABCD])\b", text.strip())
        return bool(found) and found.group(1) == row["gold"]
    found = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not found:
        return False
    try:
        return abs(float(found[-1].replace(",", "")) - float(row["gold"])) < 1e-6
    except ValueError:
        return False


def _value(text, i):
    """(value, next index) of the Gemma tool-format value that starts at text[i]."""
    if text.startswith(QUOTE, i):
        end = text.index(QUOTE, i + len(QUOTE))
        return text[i + len(QUOTE):end], end + len(QUOTE)
    if text[i] == "{":
        out, i = {}, i + 1
        while text[i] != "}":
            colon = text.index(":", i)
            out[text[i:colon].strip()], i = _value(text, colon + 1)
            i += text[i] == ","
        return out, i + 1
    if text[i] == "[":
        out, i = [], i + 1
        while text[i] != "]":
            item, i = _value(text, i)
            out.append(item)
            i += text[i] == ","
        return out, i + 1
    end = i
    while end < len(text) and text[end] not in ",}]":
        end += 1
    word = text[i:end].strip()
    return {"true": True, "false": False, "null": None}.get(word, None) if word in ("true", "false", "null") else json.loads(word), end


def tool_calls(raw):
    """[(name, arguments)] for every call in a raw answer; a call that cannot be read is (name, None)."""
    out = []
    for name, body in re.findall(r"<\|tool_call>call:([^{\s]+)(\{.*?\})<tool_call\|>", raw or "", re.S):
        try:
            arguments, _ = _value(body, 0)
        except (ValueError, IndexError):
            arguments = None
        out.append((name, arguments))
    return out


def tool_correct(row, raw):
    calls = tool_calls(raw)
    return len(calls) == 1 and calls[0][0] == row["gold"]["name"] and calls[0][1] == row["gold"]["arguments"]


def ifeval_followed(row, text):
    """[followed] per instruction of an IFEval row, strict."""
    import instructions_registry      # noqa: PLC0415 - the IFEval checker files of lm_eval, in a folder on PYTHONPATH
    import langdetect      # noqa: PLC0415

    langdetect.DetectorFactory.seed = 0          # the language checker samples; without a seed a borderline answer can flip between runs

    out = []
    for name, kwargs in zip(row["instruction_id_list"], row["kwargs"]):
        instruction = instructions_registry.INSTRUCTION_DICT[name](name)
        instruction.build_description(**{k: v for k, v in kwargs.items() if v is not None})
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=row["prompt"])
        out.append(bool(text.strip() and instruction.check_following(text)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = lambda name: [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]      # noqa: E731
    closed, wide = [r for r in rows("regression_prompts_v1.jsonl") if r["kind"] in ("mmlu", "gsm8k")], rows("general_check_v2.jsonl")
    out, per_row = {}, {}
    for item in args.model:
        label, closed_file, wide_file = item.split("|")
        a, b = (json.loads(Path(f).read_text())["outputs"] for f in (closed_file, wide_file))
        flags = {r["id"]: closed_correct(r, a[r["id"]]["greedy"]) for r in closed}
        followed = {r["id"]: ifeval_followed(r, b[r["id"]]["greedy"]) for r in wide if r["kind"] == "ifeval"}
        flags.update({k: all(v) for k, v in followed.items()})
        flags.update({r["id"]: tool_correct(r, b[r["id"]].get("raw", "")) for r in wide if r["kind"] == "tool"})
        count = lambda kind: (sum(flags[r["id"]] for r in closed + wide if r["kind"] == kind), sum(r["kind"] == kind for r in closed + wide))      # noqa: E731,B023
        tools = [r for r in wide if r["kind"] == "tool"]
        out[label] = dict(knowledge_mmlu=count("mmlu"), math_gsm8k=count("gsm8k"), instruction_following_ifeval=count("ifeval"), tool_use=count("tool"),
                          percent={k: round(100 * count(k)[0] / count(k)[1], 1) for k in ("mmlu", "gsm8k", "ifeval", "tool")},
                          ifeval_instructions=(sum(sum(v) for v in followed.values()), sum(len(v) for v in followed.values())),
                          tool_detail=dict(made_one_call=sum(len(tool_calls(b[r["id"]].get("raw", ""))) == 1 for r in tools),
                                           right_function=sum(len(c := tool_calls(b[r["id"]].get("raw", ""))) == 1 and c[0][0] == r["gold"]["name"] for r in tools)),
                          cut_at_token_limit=sum(v.get("new_tokens", 0) >= 1200 for v in b.values()), answers_that_are_scene_specs=sum('"size_m"' in v["greedy"] for v in list(a.values()) + list(b.values())))
        per_row[label] = flags
    first = args.model[0].split("|")[0]
    for label in out:
        if label != first:
            out[label]["points_against_" + first] = {k: round(out[label]["percent"][k] - out[first]["percent"][k], 1) for k in out[label]["percent"]}
    Path(args.out).write_text(json.dumps(dict(note="Exact-match checks; no grader model.", models=out), indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
