"""Evidence pages for object sizes: for each name, find up to three web pages that state the dimensions of that
object, read them with the quote-checked reader, and reject pages about another thing. Paid (Firecrawl credits
and OpenAI); raw responses and readings stay outside the repo. Nothing is scored here.

Per name: one search without page text (2 credits), then the result pages are scraped in order (about 1 credit
each) and read. A page is "accepted" when the reader says its numbers describe one such object and a verbatim
quote supports each of three extents (scenespec.sizes.quoted); it is "partial" when it is about the object and
a quote supports one or two sizes. Scraping stops at three accepted pages, or at three pages of either kind once
six pages have been scraped, or at ten pages.

    python -m scenespec.sizes.fresh_refs --names <names.json> --raw <dir outside the repo> --max_credits 400 --budget part8 --cap 40 --out <evidence.json>
"""
import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.sizes.quoted import Rejected, measurement_cm, page_extents_cm
from scenespec.sizes.read_pages import PROMPT, excerpt
from scenespec.sizes.scrape import call, remaining_credits
from scenespec.teacher.paid import OverCap, chat

MODEL, QUERY = "gpt-6.2-sol", "{phrase} dimensions length width height cm"
WANTED, SOFT_SCRAPES, MAX_SCRAPES = 3, 6, 10
SKIP = ("facebook.com", "instagram.com", "tiktok.com", "youtube.com", "pinterest.", "x.com", "twitter.com", "linkedin.com")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("names", "raw", "budget", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--max_credits", type=int, required=True)
    ap.add_argument("--cap", type=float, required=True)
    args = ap.parse_args()
    key, raw = os.environ["FIRECRAWL_API_KEY"], Path(args.raw).expanduser()
    raw.mkdir(parents=True, exist_ok=True)
    names = json.loads(Path(args.names).read_text())["names"]          # [{"name", "phrase"}]
    start, lock, used = remaining_credits(key), threading.Lock(), [0]

    def fetch(file, path, body, guess):
        """The cached response, or a new call if the credit cap leaves room; None when it does not or the call fails."""
        if file.exists():
            return json.loads(file.read_text())["response"]
        with lock:
            if used[0] + guess > args.max_credits:
                return None
            used[0] += guess
        try:
            response = call(key, path, body)
        except Exception as error:      # a page that cannot be fetched is skipped
            file.with_suffix(".failed").write_text(str(error)[:200])
            return None
        file.write_text(json.dumps(dict(fetched=time.strftime("%Y-%m-%dT%H:%M:%S%z"), response=response)))
        return response

    def one(item):
        name, phrase = item["name"], item["phrase"]
        slug = name.replace(" ", "_")
        out = dict(name=name, phrase=phrase, accepted=[], partial=[], rejected=[], scraped=0)
        search = fetch(raw / f"search__{slug}.json", "/v2/search", {"query": QUERY.format(phrase=phrase), "limit": 10}, 2)
        if search is None:
            out["note"] = "not searched (credit cap or a failed call)"
            return out
        for page in search["data"].get("web", []):
            url = page["url"].split("?srsltid")[0]
            if len(out["accepted"]) >= WANTED or out["scraped"] >= MAX_SCRAPES or (len(out["accepted"]) + len(out["partial"]) >= WANTED and out["scraped"] >= SOFT_SCRAPES):
                break
            if url.lower().endswith(".pdf") or any(s in url.lower() for s in SKIP) or (raw / f"page__{slug}__{hashlib.sha256(url.encode()).hexdigest()[:10]}.failed").exists():
                continue
            scraped = fetch(raw / f"page__{slug}__{hashlib.sha256(url.encode()).hexdigest()[:10]}.json", "/v2/scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True}, 1)
            if scraped is None:
                continue
            out["scraped"] += 1
            text = excerpt((scraped.get("data") or {}).get("markdown") or "")
            if not text:
                out["rejected"].append(dict(url=url, reason="no size on the page"))
                continue
            reading_file = raw / f"reading__{slug}__{hashlib.sha256(url.encode()).hexdigest()[:10]}.json"
            if reading_file.exists():
                reading = json.loads(reading_file.read_text())
            else:
                try:
                    answer, _ = chat(MODEL, PROMPT.format(phrase=phrase, url=url, text=text), args.budget, args.cap, max_tokens=3000)
                    reading = json.loads(answer)
                except OverCap as error:
                    out["note"] = str(error)
                    break
                except (RuntimeError, ValueError) as error:
                    out["rejected"].append(dict(url=url, reason=f"reader failed: {str(error)[:80]}"))
                    continue
                reading_file.write_text(json.dumps(reading))
            got = page_extents_cm(reading, text)
            if got["extents_cm"]:
                out["accepted"].append(dict(url=url, item=got["item_measured"], extents_cm=got["extents_cm"], quotes=[m.get("quote", "") for m in reading.get("measurements", [])][:4]))
            elif "not_the_item" in got["rejected"]:
                out["rejected"].append(dict(url=url, item=got["item_measured"], reason="about a different thing"))
            else:
                sizes = {}
                for m in reading.get("measurements", []):
                    try:
                        dimension, span = measurement_cm(m, text)
                    except Rejected:
                        continue
                    sizes.setdefault(dimension, dict(cm=span, quote=m.get("quote", "")))
                if sizes:
                    out["partial"].append(dict(url=url, item=got["item_measured"], sizes=sizes))
                else:
                    out["rejected"].append(dict(url=url, item=got["item_measured"], reason="no size a quote supports"))
        return out

    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(one, names))
    end = remaining_credits(key)
    summary = dict(names=len(rows), with_three_pages_stating_a_size=sum(len(r["accepted"]) + len(r["partial"]) >= 3 for r in rows), with_no_page_stating_a_size=sum(not r["accepted"] and not r["partial"] for r in rows),
                   with_a_three_size_page=sum(bool(r["accepted"]) for r in rows), with_three_accepted=sum(len(r["accepted"]) >= 3 for r in rows), with_two=sum(len(r["accepted"]) == 2 for r in rows), with_one=sum(len(r["accepted"]) == 1 for r in rows),
                   with_none=sum(not r["accepted"] for r in rows), pages_scraped=sum(r["scraped"] for r in rows), pages_about_a_different_thing=sum(x["reason"] == "about a different thing" for r in rows for x in r["rejected"]),
                   credits_before=start, credits_after=end, credits_used=start - end)
    Path(args.out).write_text(json.dumps(dict(name=Path(args.out).stem, query=QUERY, summary=summary, names=rows), indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
