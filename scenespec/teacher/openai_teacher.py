"""Ask an OpenAI model for scene specs: the same prompt and schema as base Gemma, one try plus k more per task.

Writes the outputs in the layout scenespec.run_pilot reads, with the token usage and cost of the run. The run
stops before it would pass --max_dollars. Standard library only; the key is read from OPENAI_API_KEY.

    python -m scenespec.teacher.openai_teacher --tasks scenespec/data/pilot_v0.jsonl --model gpt-6.2-sol \
        --usd_per_m_input 2 --usd_per_m_output 10 --max_dollars 5 --out scenespec/results/teacher_gpt-6.2-sol_pilot_v0_outputs.json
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

URL = "https://api.openai.com/v1/chat/completions"
RETRIES = 10


def ask(key, model, messages, max_tokens):
    """(text, usage) of one answer. Sampling settings are the model's defaults: reasoning models refuse a temperature."""
    body = json.dumps({"model": model, "messages": messages, "max_completion_tokens": max_tokens}).encode()
    for attempt in range(RETRIES):
        request = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.load(response)
            return (result["choices"][0]["message"].get("content") or "").strip(), result["usage"]
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == RETRIES - 1:
                raise RuntimeError(f"OpenAI returned {error.code}: {error.read().decode()[:300]}") from error
            time.sleep(min(60, 3 * 2 ** attempt))        # a rate limit clears within the minute
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == RETRIES - 1:
                raise RuntimeError(f"OpenAI unreachable: {error}") from error
            time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError("unreachable")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", type=int, default=5, help="answers per task beyond the first")
    ap.add_argument("--max_tokens", type=int, default=4000, help="cap on reasoning plus answer tokens per call")
    ap.add_argument("--usd_per_m_input", type=float, required=True)
    ap.add_argument("--usd_per_m_output", type=float, required=True)
    ap.add_argument("--usd_per_m_cached_input", type=float, help="price of input tokens the API served from its prompt cache; default one tenth of the input price")
    ap.add_argument("--max_dollars", type=float, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fewshot", help="JSONL of verified examples: the checker's rules are spelled out and the examples shown before each task")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = os.environ["OPENAI_API_KEY"]
    with open(args.tasks) as f:
        tasks = [json.loads(line) for line in f]
    lock = threading.Lock()
    cached_price = args.usd_per_m_input / 10 if args.usd_per_m_cached_input is None else args.usd_per_m_cached_input
    spent = dict(input_tokens=0, cached_input_tokens=0, output_tokens=0, reasoning_tokens=0, calls=0, skipped_for_cap=0, failed_calls=0, last_error="")
    # a repeated prompt prefix is billed at the cached price; counting it at the full price overstated the re-ask run
    dollars = lambda: ((spent["input_tokens"] - spent["cached_input_tokens"]) * args.usd_per_m_input + spent["cached_input_tokens"] * cached_price      # noqa: E731
                       + spent["output_tokens"] * args.usd_per_m_output) / 1e6

    def one(prompt):
        with lock:
            if dollars() >= args.max_dollars:
                spent["skipped_for_cap"] += 1
                return None
        try:
            text, usage = ask(key, args.model, prompt, args.max_tokens)
        except RuntimeError as error:          # one lost call must not lose the run: the answer is recorded as empty
            with lock:
                spent["failed_calls"] += 1
                spent["last_error"] = str(error)[:200]
            return None
        with lock:
            spent["calls"] += 1
            spent["input_tokens"] += usage["prompt_tokens"]
            spent["cached_input_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            spent["output_tokens"] += usage["completion_tokens"]
            spent["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        return text

    start = time.time()
    examples = [json.loads(line) for line in Path(args.fewshot).read_text().splitlines() if line.strip()] if args.fewshot else None
    prompts = {task["id"]: build_fewshot_messages(task["text"], task["contract"], examples) if examples else [{"role": "user", "content": build_prompt(task["text"], task["contract"])}]
               for task in tasks}
    first_id = tasks[0]["id"]
    first = one(prompts[first_id])           # one call alone, so a wrong model name or price shows before the rest is spent
    print(json.dumps(dict(first_call=spent, dollars=round(dollars(), 4), answer=first[:200])), flush=True)
    jobs = [(task["id"], k) for task in tasks for k in range(args.samples + 1) if (task["id"], k) != (first_id, 0)]
    with ThreadPoolExecutor(args.workers) as pool:
        answers = dict(zip(jobs, pool.map(lambda job: one(prompts[job[0]]), jobs)))
    answers[(first_id, 0)] = first
    outputs = {task["id"]: dict(greedy=answers[(task["id"], 0)] or "", sampled=[answers[(task["id"], k)] or "" for k in range(1, args.samples + 1)]) for task in tasks}
    result = dict(run=f"teacher-{args.model}", service="openai", model=args.model, samples=args.samples, max_tokens=args.max_tokens, sampling="model defaults", fewshot=args.fewshot or "",
                  seconds=round(time.time() - start, 1), usd_per_m_input=args.usd_per_m_input, usd_per_m_output=args.usd_per_m_output, usd_per_m_cached_input=cached_price, dollars=round(dollars(), 4), **spent, outputs=outputs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "outputs"}))


if __name__ == "__main__":
    main()
