"""Read object sizes out of the raw Firecrawl pages with an OpenAI model, keeping only what a verbatim quote
supports (scenespec.sizes.quoted). Paid: ask the participant first. Standard library only; key in OPENAI_API_KEY.

Only the parts of a page near a number with a length unit are sent. The model copies numbers as printed and does
no arithmetic; units and conversion are this code's job. Readings are cached per page, so a rerun asks nothing twice.

    python -m scenespec.sizes.read_pages --raw <dir> --queries scenespec/data/size_queries_v3.json --model gpt-6.2-sol \
        --usd_per_m_input 2 --usd_per_m_output 10 --max_dollars 15 --cache <dir>/readings.jsonl
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.sizes.extract import PATTERNS

URL = "https://api.openai.com/v1/chat/completions"
WINDOW, MAX_CHARS, PAGES_PER_SEARCH = 500, 5000, 5
PROMPT = """You read part of a web page and report the physical size of one thing: "{phrase}".

Answer with one JSON object and nothing else:
{{"item_measured": "<what the page's numbers describe, in a few words>",
 "is_the_item_itself": true or false,
 "measurements": [{{"dimension": "length" | "width" | "height" | "thickness" | "diameter", "value": "<the number exactly as printed>", "quote": "<a short verbatim piece of the page that holds that number>", "unit_quote": "<verbatim table heading that names the unit, or empty>"}}]}}

Rules:
- "is_the_item_itself" is true only when the numbers are the size of ONE "{phrase}" of an ordinary kind. It is false for a plant or tree, a set or pack of many, a package or shipping box, a part of the item, or a different thing.
- Copy every number exactly as printed. Do not convert units and do not calculate. A range is copied as printed, for example "10 - 12".
- "quote" must be copied character for character from the page, 5 to 80 characters, and must hold the number. If the unit is printed next to the number, the quote must hold it too.
- If the unit is only in a table heading, copy that heading into "unit_quote".
- Give each dimension at most once, for the most typical variant on the page. Use "diameter" only when the page says diameter or the thing is round.
- If the page gives no size for the thing, return an empty "measurements" list.

Page: {url}
Text:
{text}"""


def excerpt(text):
    """The parts of a page within WINDOW characters of a dimension-like match, joined, at most MAX_CHARS. Empty when
    the page has no such match: it is then not sent at all."""
    spans = sorted((max(0, m.start() - WINDOW), m.end() + WINDOW) for _, pattern in PATTERNS for m in pattern.finditer(text))
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    out = ""
    for start, end in merged:
        if len(out) + (end - start) > MAX_CHARS:
            break
        out += text[start:end] + "\n...\n"
    return out


def ask(key, model, prompt):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_completion_tokens": 3000, "response_format": {"type": "json_object"}}).encode()
    for attempt in range(8):
        request = urllib.request.Request(URL, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                result = json.load(response)
            return (result["choices"][0]["message"].get("content") or "").strip(), result["usage"]
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == 7:
                raise RuntimeError(f"OpenAI returned {error.code}: {error.read().decode()[:300]}") from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == 7:
                raise RuntimeError(f"OpenAI unreachable: {error}") from error
        time.sleep(min(60, 3 * 2 ** attempt))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--usd_per_m_input", type=float, required=True)
    ap.add_argument("--usd_per_m_output", type=float, required=True)
    ap.add_argument("--max_dollars", type=float, required=True)
    ap.add_argument("--cache", required=True, help="JSONL of readings, appended to; keep it outside the repo with the raw pages")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="read at most this many pages (for a first small test)")
    args = ap.parse_args()
    key, phrases = os.environ["OPENAI_API_KEY"], json.loads(Path(args.queries).read_text())["phrases"]
    cache = Path(args.cache)
    done = {json.loads(line)["page_id"] for line in cache.read_text().splitlines()} if cache.exists() else set()
    jobs, seen = [], set()
    for file in sorted(Path(args.raw).glob("*__*__*.json")):
        record = json.loads(file.read_text())
        for page in record["response"]["data"].get("web", [])[:PAGES_PER_SEARCH]:
            url = page["url"].split("?srsltid")[0]
            page_id = hashlib.sha256(f"{record['name']}|{url}".encode()).hexdigest()[:16]
            text = excerpt(page.get("markdown") or "")
            if page_id in done or page_id in seen or not text:
                continue
            seen.add(page_id)
            jobs.append(dict(page_id=page_id, name=record["name"], url=url, text=text))
    jobs = jobs[: args.limit] if args.limit else jobs
    lock, spent, stats = threading.Lock(), [0.0], dict(asked=0, failed=0, skipped_for_cap=0)

    def read(job):
        with lock:
            if spent[0] >= args.max_dollars:
                stats["skipped_for_cap"] += 1
                return
        try:
            answer, usage = ask(key, args.model, PROMPT.format(phrase=phrases[job["name"]], url=job["url"], text=job["text"]))
            reading = json.loads(answer)
        except (RuntimeError, ValueError) as error:
            with lock:
                stats["failed"] += 1
            print("failed:", job["url"], str(error)[:200])
            return
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)          # billed at a tenth of the input price
        cost = ((usage["prompt_tokens"] - cached) * args.usd_per_m_input + cached * args.usd_per_m_input / 10 + usage["completion_tokens"] * args.usd_per_m_output) / 1e6
        with lock:
            spent[0] += cost
            stats["asked"] += 1
            with cache.open("a") as f:
                f.write(json.dumps(dict(page_id=job["page_id"], name=job["name"], url=job["url"], model=args.model, reading=reading, excerpt=job["text"],
                                        prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"], usd=round(cost, 5))) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(read, jobs))
    print(json.dumps(dict(pages_to_read=len(jobs), already_cached=len(done), **stats, usd_this_run=round(spent[0], 2))))


if __name__ == "__main__":
    main()
