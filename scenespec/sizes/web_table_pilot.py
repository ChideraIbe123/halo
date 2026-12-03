"""Pilot of the web size table: for each name, search the web for typical dimensions, read three extents in cm out
of what comes back with a quote-checked reader, and keep the per-extent median over sources. Paid (Firecrawl
credits and OpenAI): ask the participant first. Raw responses and readings stay outside the repo.

Two passes, so the cost of each is measured on its own:
  snippets  one search per name with no page text; the reader sees each result's title and snippet.
  pages     for names still without a three-size source, the top result pages are scraped and read.
A size is kept only when a verbatim quote supports each number (scenespec.sizes.quoted), as for the checker's
reference pages. The reviewed ranges are used only to report how often the table lands inside them.

    python -m scenespec.sizes.web_table_pilot search --names <names.json> --raw <dir> --max_credits 300
    python -m scenespec.sizes.web_table_pilot pages  --names <names.json> --raw <dir> --max_credits 280 --per_name 2
    python -m scenespec.sizes.web_table_pilot read   --names <names.json> --raw <dir> --model gpt-6.2-sol --max_dollars 5
    python -m scenespec.sizes.web_table_pilot table  --names <names.json> --raw <dir> --out scenespec/data/web_size_pilot_v0.json
"""
import argparse
import hashlib
import json
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.sizes.quoted import page_extents_cm
from scenespec.sizes.read_pages import PROMPT, ask, excerpt
from scenespec.sizes.scrape import call, remaining_credits

DATA = Path(__file__).parents[1] / "data"
QUERY = "{name} dimensions length width height cm"
USD_PER_M = (2.0, 10.0)


def sources(raw, name):
    """[(kind, url, text)] for one name: every search result's title and snippet, then every scraped page."""
    out, file = [], raw / f"search__{name}.json"
    if file.exists():
        for page in json.loads(file.read_text())["response"]["data"].get("web", []):
            out.append(("snippet", page["url"], f"{page.get('title') or ''}\n{page.get('description') or ''}"))
    for file in sorted(raw.glob(f"page__{name}__*.json")):
        record = json.loads(file.read_text())
        out.append(("page", record["url"], (record["response"].get("data") or {}).get("markdown") or ""))
    return out


def three_size_sources(raw, name, readings):
    out = []
    for kind, url, text in sources(raw, name):
        row = readings.get(hashlib.sha256(f"{name}|{kind}|{url}".encode()).hexdigest()[:16])
        if row:
            got = page_extents_cm(row["reading"], row["excerpt"])
            if got["extents_cm"]:
                out.append(dict(kind=kind, url=url, extents_cm=[round((lo + hi) / 2, 2) for lo, hi in got["extents_cm"]], item=got["item_measured"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("search", "pages", "read", "table"))
    ap.add_argument("--names", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--max_credits", type=int, default=0)
    ap.add_argument("--per_name", type=int, default=2)
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--max_dollars", type=float, default=0.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    names, raw = json.loads(Path(args.names).read_text())["names"], Path(args.raw).expanduser()
    raw.mkdir(parents=True, exist_ok=True)
    cache = raw / "readings.jsonl"
    readings = {json.loads(line)["page_id"]: json.loads(line) for line in cache.read_text().splitlines()} if cache.exists() else {}
    lock = threading.Lock()
    if args.step in ("search", "pages"):
        key = os.environ["FIRECRAWL_API_KEY"]
        start, spent = remaining_credits(key), [0]
        if args.step == "search":
            jobs = [(raw / f"search__{name}.json", "/v2/search", {"query": QUERY.format(name=name), "limit": 10}, dict(name=name, query=QUERY.format(name=name))) for name in names]
        else:
            jobs = []
            for name in names:
                if three_size_sources(raw, name, readings):
                    continue
                urls = [url for kind, url, _ in sources(raw, name) if kind == "snippet" and not url.lower().endswith(".pdf")][: args.per_name]
                jobs += [(raw / f"page__{name}__{hashlib.sha256(url.encode()).hexdigest()[:10]}.json", "/v2/scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True}, dict(name=name, url=url)) for url in urls]
        jobs = [job for job in jobs if not job[0].exists()]

        def fetch(job):
            file, path, body, meta = job
            with lock:
                if spent[0] + 10 > args.max_credits:          # leave room for the calls in flight
                    return
            try:
                result = call(key, path, body)
            except Exception as error:      # a page that cannot be fetched is skipped and reported
                print("failed:", meta, str(error)[:120])
                return
            used = result.get("creditsUsed") or (result.get("data") or {}).get("metadata", {}).get("creditsUsed") or 0
            file.write_text(json.dumps(dict(meta, fetched=time.strftime("%Y-%m-%dT%H:%M:%S%z"), credits=used, response=result)))
            with lock:
                spent[0] += used or 2

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(fetch, jobs))
        end = remaining_credits(key)
        print(json.dumps(dict(step=args.step, calls_planned=len(jobs), credits_before=start, credits_after=end, credits_used=start - end)))
    elif args.step == "read":
        key, usd, stats = os.environ["OPENAI_API_KEY"], [0.0], dict(asked=0, failed=0, no_size_text=0)
        jobs = []
        for name in names:
            for kind, url, text in sources(raw, name):
                page_id, part = hashlib.sha256(f"{name}|{kind}|{url}".encode()).hexdigest()[:16], excerpt(text)
                if page_id in readings:
                    continue
                if not part:
                    stats["no_size_text"] += 1
                    continue
                jobs.append(dict(page_id=page_id, name=name, kind=kind, url=url, text=part))

        def read(job):
            with lock:
                if usd[0] >= args.max_dollars:
                    return
            try:
                answer, usage = ask(key, args.model, PROMPT.format(phrase=job["name"], url=job["url"], text=job["text"]))
                reading = json.loads(answer)
            except (RuntimeError, ValueError) as error:
                with lock:
                    stats["failed"] += 1
                print("failed:", job["url"], str(error)[:120])
                return
            cost = (usage["prompt_tokens"] * USD_PER_M[0] + usage["completion_tokens"] * USD_PER_M[1]) / 1e6
            with lock:
                usd[0] += cost
                stats["asked"] += 1
                with cache.open("a") as f:
                    f.write(json.dumps(dict(page_id=job["page_id"], name=job["name"], kind=job["kind"], url=job["url"], reading=reading, excerpt=job["text"], usd=round(cost, 5))) + "\n")

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(read, jobs))
        print(json.dumps(dict(step="read", to_read=len(jobs), **stats, usd_this_run=round(usd[0], 2))))
    else:
        reviewed = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["objects"]
        table, credits = {}, dict(search=0, pages=0)
        for file in raw.glob("*__*.json"):
            credits["search" if file.name.startswith("search__") else "pages"] += json.loads(file.read_text()).get("credits") or 0
        for name in names:
            kept = three_size_sources(raw, name, readings)
            entry = dict(sources=len(kept), snippet_sources=sum(s["kind"] == "snippet" for s in kept), searched=(raw / f"search__{name}.json").exists(), pages_scraped=len(list(raw.glob(f"page__{name}__*.json"))))
            for label, rows in (("all", kept), ("snippets_only", [s for s in kept if s["kind"] == "snippet"])):
                if rows:
                    median = [round(statistics.median(s["extents_cm"][k] for s in rows), 2) for k in range(3)]
                    ref = reviewed[name]
                    entry[label] = dict(median_cm=median, inside_reviewed_range=all(lo * 100 <= v <= hi * 100 for v, lo, hi in zip(median, ref["low"], ref["high"])))
            entry["reviewed_range_cm"] = [[round(lo * 100, 2), round(hi * 100, 2)] for lo, hi in zip(reviewed[name]["low"], reviewed[name]["high"])]
            entry["source_list"] = kept
            table[name] = entry
        n = len(names)
        share = lambda label: dict(names=sum(label in e for e in table.values()), inside=sum(e.get(label, {}).get("inside_reviewed_range") is True for e in table.values()))      # noqa: E731
        summary = dict(names=n, searched=sum(e["searched"] for e in table.values()), coverage_all=share("all"), coverage_snippets_only=share("snippets_only"),
                       names_with_two_or_more_sources=sum(e["sources"] >= 2 for e in table.values()), pages_scraped=sum(e["pages_scraped"] for e in table.values()), credits_reported=credits,
                       readings=len(readings), usd_reading=round(sum(r.get("usd", 0) for r in readings.values()), 2))
        Path(args.out).write_text(json.dumps(dict(name="web_size_pilot_v0", note="Pilot on training names only. The reviewed ranges are used only to report agreement.", query=QUERY, summary=summary, names=table), indent=1) + "\n")
        print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
