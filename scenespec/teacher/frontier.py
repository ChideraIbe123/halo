"""One answer per task from an OpenAI model (or an OpenAI-compatible service, with --url and --key_env) at a chosen reasoning effort ("default" sends none), for the frontier line on dev. Paid.

Every answer is cached per (prompt kind, task id), so a rerun asks nothing twice. The run stops before it would
pass --max_dollars, counting what the cache already cost; with --ledger_line every call is also added to that line
of the shared ledger (scenespec/teacher/paid.py) and the cap counts the whole line, over every cache. Standard library only; the key is read from
OPENAI_API_KEY. It refuses the frozen test file.

    python -m scenespec.teacher.frontier --tasks scenespec/data/dev_v0_plus_dev2_v0.jsonl --model gpt-6.2-astra --effort xhigh \
        --usd_per_m_input 8 --usd_per_m_output 40 --max_dollars 95 --cache <file outside the repo> [--fewshot scenespec/data/fewshot_v1.jsonl] [--limit 6] --out <outputs.json>
"""
import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.prompt import build_fewshot_messages, build_prompt
from scenespec.teacher import paid

URL = "https://api.openai.com/v1/chat/completions"


def ask(key, model, messages, effort, max_tokens, url=URL, extra=None, timeout=900, attempts=10):
    body = json.dumps({"model": model, "messages": messages, "max_completion_tokens": max_tokens, **({} if effort == "default" else {"reasoning_effort": effort}), **(extra or {})}).encode()
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "python-client"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.load(response)
            return (result["choices"][0]["message"].get("content") or "").strip(), result["usage"]
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise RuntimeError(f"OpenAI returned {error.code}: {error.read().decode()[:300]}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == attempts - 1:
                raise RuntimeError(f"OpenAI unreachable: {error}") from error
        time.sleep(min(60, 3 * 2 ** attempt))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tasks", "model", "effort", "cache", "out"):
        ap.add_argument(f"--{name}", required=True)
    for name in ("usd_per_m_input", "usd_per_m_output", "max_dollars"):
        ap.add_argument(f"--{name}", type=float, required=True)
    ap.add_argument("--fewshot", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=32000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--estimate_note", default="")
    ap.add_argument("--url", default=URL, help="chat completions endpoint of an OpenAI-compatible service")
    ap.add_argument("--key_env", default="OPENAI_API_KEY")
    ap.add_argument("--service", default="openai")
    ap.add_argument("--usd_per_m_cached", type=float, default=None, help="price of cached input; default a tenth of the input price")
    ap.add_argument("--cap_room", type=float, default=1.5, help="dollars kept free under the cap per worker, for the calls in flight")
    ap.add_argument("--ledger_line", default="", help="budget line of the shared ledger; the cap then counts this line")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per request")
    ap.add_argument("--attempts", type=int, default=10)
    ap.add_argument("--extra", default="", help="JSON object merged into the request body, for a service's own settings")
    args = ap.parse_args()
    if "test_v0" in args.tasks:
        raise SystemExit("the frozen test set is not answered from here")
    key, kind = os.environ[args.key_env], "fewshot" if args.fewshot else "plain"
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    tasks = tasks[: args.limit] if args.limit else tasks
    examples = [json.loads(line) for line in Path(args.fewshot).read_text().splitlines() if line.strip()] if args.fewshot else None
    cache = Path(args.cache).expanduser()
    rows = [json.loads(line) for line in cache.read_text().splitlines()] if cache.exists() else []
    done = {(r["kind"], r["id"]): r for r in rows if r["model"] == args.model and r["effort"] == args.effort}
    lock, spent, stats = threading.Lock(), [paid.spent(args.ledger_line) if args.ledger_line else sum(r["usd"] for r in rows)], dict(asked=0, failed=0, skipped_for_cap=0)
    extra, cached_price = json.loads(args.extra) if args.extra else None, args.usd_per_m_input / 10 if args.usd_per_m_cached is None else args.usd_per_m_cached

    def one(task):
        if (kind, task["id"]) in done:
            return
        with lock:
            if spent[0] + args.cap_room * args.workers >= args.max_dollars:          # room for the calls in flight
                stats["skipped_for_cap"] += 1
                return
        messages = build_fewshot_messages(task["text"], task["contract"], examples) if examples else [{"role": "user", "content": build_prompt(task["text"], task["contract"])}]
        try:
            text, usage = ask(key, args.model, messages, args.effort, args.max_tokens, args.url, extra, args.timeout, args.attempts)
        except RuntimeError as error:
            with lock:
                stats["failed"] += 1
            print("failed:", task["id"], str(error)[:200], flush=True)
            return
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        billed_output = usage["completion_tokens"] + (reasoning if args.service == "xai" else 0)          # xAI reports reasoning tokens outside completion_tokens and bills them as output
        usd = ((usage["prompt_tokens"] - cached) * args.usd_per_m_input + cached * cached_price + billed_output * args.usd_per_m_output) / 1e6
        row = dict(kind=kind, id=task["id"], model=args.model, effort=args.effort, text=text, input_tokens=usage["prompt_tokens"], cached_input_tokens=cached, output_tokens=usage["completion_tokens"],
                   reasoning_tokens=reasoning, usd=round(usd, 5))
        with lock:
            spent[0] += usd
            if args.ledger_line:
                paid._add(args.ledger_line, usd)
            stats["asked"] += 1
            done[(kind, task["id"])] = row
            with cache.open("a") as f:
                f.write(json.dumps(row) + "\n")

    start = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, tasks))
    mine = [done[(kind, t["id"])] for t in tasks if (kind, t["id"]) in done]
    total = lambda key_: sum(r[key_] for r in mine)      # noqa: E731
    result = dict(run=f"frontier-{args.model}", service=args.service, url=args.url, extra=extra, usd_per_m_cached=cached_price, ledger_line=args.ledger_line, model=args.model, reasoning_effort=args.effort, prompt=kind, fewshot=args.fewshot, max_tokens=args.max_tokens, sampling="model defaults",
                  tasks=len(tasks), answered=len(mine), empty_answers=sum(not r["text"] for r in mine), usd_per_m_input=args.usd_per_m_input, usd_per_m_output=args.usd_per_m_output,
                  input_tokens=total("input_tokens"), cached_input_tokens=total("cached_input_tokens"), output_tokens=total("output_tokens"), reasoning_tokens=total("reasoning_tokens"),
                  dollars=round(total("usd"), 2), dollars_whole_cache=round(spent[0], 2), estimate_before_full_run=args.estimate_note, seconds_this_run=round(time.time() - start, 1), **stats,
                  outputs={t["id"]: dict(greedy=done[(kind, t["id"])]["text"] if (kind, t["id"]) in done else "", sampled=[]) for t in tasks})
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "outputs"}))


if __name__ == "__main__":
    main()
