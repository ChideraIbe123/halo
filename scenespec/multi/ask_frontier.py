"""One answer per v1 prompt from an OpenAI model (or an OpenAI-compatible service, with --url, --key_env and --service), for the context rows of the v1 table. Paid; cached per prompt id.

    python -m scenespec.multi.ask_frontier --prompts <prompts.jsonl> --model gpt-6.2-sol --usd_per_m_input 2 --usd_per_m_output 10 --max_dollars 8 --cache <file outside the repo> --out <outputs.json>
"""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.teacher.frontier import URL, ask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("prompts", "model", "cache", "out"):
        ap.add_argument(f"--{name}", required=True)
    for name in ("usd_per_m_input", "usd_per_m_output", "max_dollars"):
        ap.add_argument(f"--{name}", type=float, required=True)
    ap.add_argument("--effort", default="default")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--url", default=URL, help="chat completions endpoint of an OpenAI-compatible service")
    ap.add_argument("--key_env", default="OPENAI_API_KEY")
    ap.add_argument("--service", default="openai")
    args = ap.parse_args()
    key = os.environ[args.key_env]
    rows = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    rows = rows[: args.limit] if args.limit else rows
    cache = Path(args.cache).expanduser()
    done = {r["id"]: r for r in (json.loads(line) for line in cache.read_text().splitlines())} if cache.exists() else {}
    lock, spent = threading.Lock(), [sum(r["usd"] for r in done.values())]

    def one(row):
        if row["id"] in done:
            return
        with lock:
            if spent[0] + 0.3 * args.workers >= args.max_dollars:
                return
        try:
            text, usage = ask(key, args.model, [{"role": "user", "content": row["prompt"]}], args.effort, 32000, args.url)
        except RuntimeError as error:
            print("failed:", row["id"], str(error)[:200], flush=True)
            return
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        billed_output = usage["completion_tokens"] + (reasoning if args.service == "xai" else 0)          # xAI reports reasoning tokens outside completion_tokens and bills them as output
        usd = ((usage["prompt_tokens"] - cached) * args.usd_per_m_input + cached * args.usd_per_m_input / 10 + billed_output * args.usd_per_m_output) / 1e6
        record = dict(id=row["id"], model=args.model, effort=args.effort, text=text, input_tokens=usage["prompt_tokens"], cached_input_tokens=cached, output_tokens=usage["completion_tokens"], usd=round(usd, 5))
        with lock:
            spent[0] += usd
            done[row["id"]] = record
            with cache.open("a") as f:
                f.write(json.dumps(record) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, rows))
    mine = [done[r["id"]] for r in rows if r["id"] in done]
    Path(args.out).write_text(json.dumps(dict(model=args.model, effort=args.effort, prompts=args.prompts, answered=len(mine), of=len(rows), dollars=round(sum(r["usd"] for r in mine), 4),
                                              input_tokens=sum(r["input_tokens"] for r in mine), output_tokens=sum(r["output_tokens"] for r in mine), outputs={r["id"]: r["text"] for r in mine})) + "\n")
    print(json.dumps(dict(answered=len(mine), of=len(rows), dollars=round(sum(r["usd"] for r in mine), 4), dollars_in_cache=round(spent[0], 4))))


if __name__ == "__main__":
    main()
