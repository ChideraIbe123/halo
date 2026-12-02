"""Find dimension mentions in the raw Firecrawl pages and list them as candidates for review.

A candidate is a number with a length unit near a dimension word, or an "a x b x c" pattern, with the text around
it. Nothing is kept automatically: scenespec/data/sizes_*.json is written from these by review, and records the
source URL of every value it keeps. A teacher-pool page whose domain the checker pool returned is dropped.

    python -m scenespec.sizes.extract --raw <dir> --out <dir>/candidates.jsonl
"""
import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlparse

UNIT = r"(?P<unit>cm|mm|centimet(?:er|re)s?|millimet(?:er|re)s?|inch(?:es)?|in\b|\"|”|″)"
NUMBER = r"\d+(?:\.\d+)?(?:\s*(?:-|–|to)\s*\d+(?:\.\d+)?)?"
PATTERNS = (
    ("product", re.compile(rf"{NUMBER}\s*(?:cm|mm|in|\"|”)?\s*[x×*]\s*{NUMBER}\s*(?:cm|mm|in|\"|”)?(?:\s*[x×*]\s*{NUMBER})?\s*{UNIT}", re.I)),
    ("labelled", re.compile(rf"(?:length|width|height|diameter|depth|thickness|size|dimensions?)\b[^.\n|]{{0,30}}?{NUMBER}\s*{UNIT}", re.I)),
    ("described", re.compile(rf"{NUMBER}\s*{UNIT}\s*(?:long|tall|wide|high|thick|deep|in diameter|diameter|in length|in height|in width)", re.I)),
)
CONTEXT = 70


def domain(url):
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = [json.loads(p.read_text()) for p in sorted(Path(args.raw).glob("*__*__*.json"))]
    checker_domains = {}
    for f in files:
        if f["pool"].startswith("checker"):
            checker_domains[(f["role"], f["name"])] = {domain(p["url"]) for p in f["response"]["data"].get("web", [])}
    pages = dropped = found = 0
    with open(args.out, "w") as out:
        for f in files:
            for page in f["response"]["data"].get("web", []):
                text = page.get("markdown") or ""
                if f["pool"] == "teacher" and domain(page["url"]) in checker_domains.get((f["role"], f["name"]), set()):
                    dropped += 1
                    continue
                pages += 1
                seen = set()
                for kind, pattern in PATTERNS:
                    for m in pattern.finditer(text):
                        if m.group(0) in seen:
                            continue
                        seen.add(m.group(0))
                        found += 1
                        context = re.sub(r"\s+", " ", text[max(0, m.start() - CONTEXT): m.end() + CONTEXT])
                        out.write(json.dumps(dict(role=f["role"], name=f["name"], pool=f["pool"], query=f["query"], url=page["url"], kind=kind, match=m.group(0), context=context)) + "\n")
    print(json.dumps(dict(files=len(files), pages_with_role=pages, teacher_pages_dropped_for_shared_domain=dropped, candidates=found)))


if __name__ == "__main__":
    main()
