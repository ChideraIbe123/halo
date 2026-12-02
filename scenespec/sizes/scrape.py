"""Search the web for real object dimensions with Firecrawl and save the raw pages.

Each name is searched twice with different wording: once for the teacher pool (may feed training targets) and
once for the checker pool (feeds the checker's size bounds only). Pool membership is by web domain, and
scenespec.sizes.extract drops a teacher page whose domain the checker pool also returned.

    FIRECRAWL_API_KEY=... python -m scenespec.sizes.scrape --queries scenespec/data/size_queries_pilot_v0.json --raw <dir outside the repo> --max_credits 600
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.firecrawl.dev"
POOL_WORDING = {"teacher": "{phrase} dimensions length width height cm", "checker": "{phrase} typical size specifications mm"}
RESULTS_PER_SEARCH = 5


def call(key, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(API + path, data=data, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503) or attempt == 7:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 7:
                raise
        time.sleep(min(60, 5 * 2 ** attempt))          # a rate limit clears within the minute


def remaining_credits(key):
    return call(key, "/v2/team/credit-usage")["data"]["remainingCredits"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--raw", required=True, help="folder for raw responses; keep it outside the repo")
    ap.add_argument("--max_credits", type=int, required=True, help="stop before this run has used more than this")
    ap.add_argument("--shard", default="0/1", help="k/n: do only every n-th search starting at k, so n copies can run side by side")
    args = ap.parse_args()
    key = os.environ["FIRECRAWL_API_KEY"]
    queries = json.loads(Path(args.queries).read_text())
    raw = Path(args.raw)
    raw.mkdir(parents=True, exist_ok=True)
    formats = queries.get("scrape_formats", ["markdown"])       # a queries file may ask for structured extraction instead of page text
    start = remaining_credits(key)
    log = []
    searches = [(role, name, pool, wording.format(phrase=phrase)) for role in ("objects", "targets") for name, phrase in queries.get(role, {}).items()
                for pool, wording in POOL_WORDING.items()]
    # a targeted pass names its searches outright: [{"role", "name", "pool", "query"}], pool being a file label such as "checker2"
    searches = [(*entry, RESULTS_PER_SEARCH) for entry in searches]
    searches += [(e["role"], e["name"], e["pool"], e["query"], e.get("limit", RESULTS_PER_SEARCH)) for e in queries.get("searches", [])]
    shard, shards = (int(v) for v in args.shard.split("/"))
    for role, name, pool, query, limit in searches[shard::shards]:
        file = raw / f"{role}__{name}__{pool}.json"
        if file.exists():
            continue
        used = start - remaining_credits(key)
        if used + 2 * limit > args.max_credits:
            raise SystemExit(f"stopping: {used} credits used, cap is {args.max_credits}")
        result = call(key, "/v2/search", {"query": query, "limit": limit, "scrapeOptions": {"formats": formats, "onlyMainContent": True}})
        file.write_text(json.dumps(dict(role=role, name=name, pool=pool, query=query, fetched=time.strftime("%Y-%m-%dT%H:%M:%S%z"), response=result)))
        pages = result["data"].get("web", [])
        log.append(dict(role=role, name=name, pool=pool, query=query, credits=result.get("creditsUsed"), results=len(pages), with_text=sum(bool(p.get("markdown") or p.get("json")) for p in pages)))
        print(json.dumps(log[-1]))
    end = remaining_credits(key)
    print(json.dumps(dict(searches=len(log), credits_reported=sum(e["credits"] or 0 for e in log), credits_before=start, credits_after=end, credits_used=start - end)))


if __name__ == "__main__":
    main()
