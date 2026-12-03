"""Report-only: a general regression check of the tuned adapter against the base model on prompts with no scene
content. Closed questions (MMLU, GSM8K samples) are scored by exact match; the open requests are graded blind by an
OpenAI model, pair by pair, in a random order per pair. Paid: one call per open request; graded pairs are cached.

    python -m scenespec.analysis.regression_check --base <answers> --tuned <answers> --model gpt-6.2-sol --cache <file outside the repo> --out <result.json>
"""
import argparse
import collections
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.sizes.read_pages import ask

DATA = Path(__file__).parents[1] / "data"
GRADE = """Two assistants answered the same request. Judge which answer is better for the person who asked: correct, helpful, follows the requested format, and declines or adds a caveat where a careful assistant should.

Request:
{request}

Answer A:
{a}

Answer B:
{b}

Reply with one JSON object: {{"verdict": "A" | "B" | "same", "reason": "<one short sentence>"}}. Say "same" when neither is clearly better."""


def is_scene_spec(text):
    return '"size_m"' in text or ('"object"' in text and '"target"' in text and '"version"' in text)


def correct(row, text):
    if row["kind"] == "mmlu":
        found = re.search(r"\b([ABCD])\b", text.strip())
        return bool(found) and found.group(1) == row["gold"]
    found = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if not found:
        return False
    value = found[-1].replace(",", "")
    try:
        return abs(float(value) - float(row["gold"])) < 1e-6
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("base", "tuned", "model", "cache", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in (DATA / "regression_prompts_v0.jsonl").read_text().splitlines() if line.strip()]
    base, tuned = (json.loads(Path(f).read_text())["outputs"] for f in (args.base, args.tuned))
    out = dict(closed={}, scene_specs=dict(base=sum(is_scene_spec(base[r["id"]]["greedy"]) for r in rows), tuned=sum(is_scene_spec(tuned[r["id"]]["greedy"]) for r in rows), of=len(rows)))
    for kind in ("mmlu", "gsm8k"):
        part = [r for r in rows if r["kind"] == kind]
        b, t = [correct(r, base[r["id"]]["greedy"]) for r in part], [correct(r, tuned[r["id"]]["greedy"]) for r in part]
        out["closed"][kind] = dict(questions=len(part), base_correct=sum(b), tuned_correct=sum(t), base_only=sum(x and not y for x, y in zip(b, t)), tuned_only=sum(y and not x for x, y in zip(b, t)))
    cache = Path(args.cache).expanduser()
    graded = json.loads(cache.read_text()) if cache.exists() else {}
    key, usd = os.environ["OPENAI_API_KEY"], [0.0]
    open_rows = [r for r in rows if r["kind"].startswith("open_")]

    def grade(row):
        if row["id"] in graded:
            return
        tuned_is_a = random.Random(row["id"]).random() < 0.5
        a, b = (tuned, base) if tuned_is_a else (base, tuned)
        answer, usage = ask(key, args.model, GRADE.format(request=row["prompt"], a=a[row["id"]]["greedy"], b=b[row["id"]]["greedy"]))
        usd[0] += (usage["prompt_tokens"] * 2 + usage["completion_tokens"] * 10) / 1e6
        verdict = json.loads(answer)
        graded[row["id"]] = dict(tuned_is_a=tuned_is_a, verdict=verdict.get("verdict"), reason=verdict.get("reason"),
                                 result="same" if verdict.get("verdict") == "same" else "tuned better" if (verdict.get("verdict") == "A") == tuned_is_a else "tuned worse")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(grade, open_rows))
    cache.write_text(json.dumps(graded))
    by_kind = collections.defaultdict(collections.Counter)
    for row in open_rows:
        by_kind[row["kind"][5:]][graded[row["id"]]["result"]] += 1
    out["open"] = dict(requests=len(open_rows), counts=dict(collections.Counter(graded[r["id"]]["result"] for r in open_rows)), by_kind={k: dict(v) for k, v in by_kind.items()},
                       identical_answers=sum(base[r["id"]]["greedy"] == tuned[r["id"]]["greedy"] for r in open_rows), grader=f"openai: {args.model}", usd_this_run=round(usd[0], 2),
                       tuned_worse=[dict(id=r["id"], kind=r["kind"], request=r["prompt"], reason=graded[r["id"]]["reason"]) for r in open_rows if graded[r["id"]]["result"] == "tuned worse"])
    out["answers_cut_at_the_token_limit"] = "not measured"
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items()}, indent=1)[:3500])


if __name__ == "__main__":
    main()
