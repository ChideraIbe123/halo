"""Build the large pool of new object names for training set v5 by a fixed rule. Paid: one OpenAI call per 25
candidates for the filter. Run with an interpreter that has pyarrow (the DROID metadata is read).

Candidates, in source order: every LVIS v1 category (multi-word ones too), the Open Images boxable classes, object
names from DROID task strings (rough parse, any frequency), and WordNet 3.1 nouns under "artifact" and "food".
A candidate's NAME is its head noun (last word), because the task parser keys an object by its head noun; its
PHRASE is the full wording. One entry per name: a one-word candidate wins, then the earlier source.
Dropped: names with a size reference; every dev, second-dev, test and held-out object name, its plurals and
compounds; names already reviewed (kept or excluded) in the v3 review files; names the parser rules out; a name
whose only candidates are several different multi-word phrases (the head noun alone would be ambiguous).
Filter, as for the LVIS list of v3: gpt-6.2-sol must say a typical one is a single solid object whose guessed
middle size is at most 7.5 cm. Its guessed sizes are kept as a guess, never as a reference.

    python -m scenespec.tasks.build_name_pool_v5 --droid_meta <dir> --lvis <file> --open_images <csv> --wordnet <data.noun> --model gpt-6.2-sol --max_dollars 14 --out scenespec/data/name_pool_v5.json
"""
import argparse
import collections
import csv
import glob
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.sizes.read_pages import ask
from scenespec.tasks import parse as P
from scenespec.tasks.build_lvis_names import BATCH, PROMPT
from scenespec.tasks.build_name_pool import DATA, ROUGH, blocked_names, why_dropped

SOURCES = ("lvis", "open_images", "droid", "wordnet")
WORD = re.compile(r"^[a-z][a-z' -]*[a-z]$")


def lvis(path):
    for definition1, definition2, name in re.findall(r"'def': (?:'((?:[^'\\]|\\.)*)'|\"([^\"]*)\"), 'name': '([^']*)'", Path(path).read_text()):
        yield re.sub(r"_\(.*\)$", "", name).replace("_", " ").lower(), definition1 or definition2


def open_images(path):
    with open(path, newline="") as f:
        for _, label in csv.reader(f):
            yield label.lower(), ""


def droid(meta):
    seen = collections.Counter()
    for file in sorted(glob.glob(str(Path(meta) / "*" / "*.parquet"))):
        for row in pq.read_table(file, columns=["tasks"]).to_pylist():
            for text in row["tasks"] or []:
                for phrase in ROUGH.findall(P.normalize(text)):
                    seen[P.head_noun(phrase.strip())] += 1
    for name, _ in seen.most_common():
        yield name, ""


def wordnet(path):
    """First lemma and gloss of every noun synset under artifact.n.01, food.n.01 and food.n.02 (WordNet 3.1 data.noun)."""
    synsets = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("  "):
            continue
        head, _, gloss = line.partition(" | ")
        parts = head.split()
        count = int(parts[3], 16)
        words = [parts[4 + 2 * k] for k in range(count)]
        pointers = parts[4 + 2 * count + 1:]
        children = [pointers[k + 1] for k in range(0, len(pointers) - 3, 4) if pointers[k] == "~" and pointers[k + 2] == "n"]
        synsets[parts[0]] = (words, gloss.split(";")[0].strip(), children)
    roots = [k for k, (words, gloss, _) in synsets.items() if words[0] in ("artifact", "food") and (gloss.startswith("a man-made object") or gloss.startswith("any substance that can be metabolized") or gloss.startswith("any solid substance"))]
    queue, done = list(roots), set(roots)
    while queue:
        words, gloss, children = synsets[queue.pop(0)]
        yield words[0].replace("_", " ").lower(), gloss
        for child in children:
            if child not in done:
                done.add(child)
                queue.append(child)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("droid_meta", "lvis", "open_images", "wordnet", "model", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--max_dollars", type=float, required=True)
    ap.add_argument("--usd_per_m_input", type=float, default=2.0)
    ap.add_argument("--usd_per_m_output", type=float, default=10.0)
    args = ap.parse_args()
    key = os.environ["OPENAI_API_KEY"]
    referenced = set(json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["objects"])
    blocked = blocked_names() | set(json.loads((DATA / "names_v3_split.json").read_text())["held_out"])
    reviewed = set()
    for file in ("sizes_names_v3_review.csv", "sizes_names_v3_lvis_review.csv", "sizes_names_v3_ycb_review.csv"):
        with open(DATA / file, newline="") as f:
            reviewed |= {row["name"].lower() for row in csv.DictReader(f)}
    raw, dropped = collections.defaultdict(list), collections.Counter()
    feeds = dict(lvis=lvis(args.lvis), open_images=open_images(args.open_images), droid=droid(args.droid_meta), wordnet=wordnet(args.wordnet))
    for source in SOURCES:
        for phrase, definition in feeds[source]:
            phrase = re.sub(r"\s+", " ", phrase).strip()
            if not WORD.match(phrase) or len(phrase.split()) > 3:
                dropped["not a plain phrase of one to three words"] += 1
                continue
            name = P.head_noun(phrase)
            reason = "already reviewed for v3" if name in reviewed else why_dropped(name, blocked, referenced)
            if reason:
                dropped[reason.split(" '")[0]] += 1
                continue
            raw[name].append(dict(phrase=phrase, source=source, definition=definition))
    candidates = []
    for name, entries in raw.items():
        single = [e for e in entries if e["phrase"] == name]
        phrases = {e["phrase"] for e in entries}
        if single:
            chosen = single[0]
        elif len(phrases) == 1:
            chosen = entries[0]
        else:
            dropped["head noun shared by several multi-word phrases only"] += 1
            continue
        candidates.append(dict(name=name, phrase=chosen["phrase"], source=chosen["source"], definition=chosen["definition"], also_in=sorted({e["source"] for e in entries} - {chosen["source"]})))
    candidates.sort(key=lambda c: (SOURCES.index(c["source"]), c["name"]))
    lock, spent, judged = threading.Lock(), [0.0], {}

    def judge(batch):
        with lock:
            if spent[0] >= args.max_dollars:
                return
        try:
            answer, usage = ask(key, args.model, PROMPT.format(names="\n".join(f"- {c['phrase']}: {c['definition'] or 'the everyday object of this name'}" for c in batch)))
            items = json.loads(answer)["items"]
        except (RuntimeError, ValueError, KeyError):
            return
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        with lock:
            spent[0] += ((usage["prompt_tokens"] - cached) * args.usd_per_m_input + cached * args.usd_per_m_input / 10 + usage["completion_tokens"] * args.usd_per_m_output) / 1e6
            for c, item in zip(batch, items):
                if isinstance(item, dict) and str(item.get("name", "")).lower() == c["phrase"]:
                    judged[c["name"]] = item

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(judge, [candidates[k: k + BATCH] for k in range(0, len(candidates), BATCH)]))
    kept = []
    for c in candidates:
        guess = judged.get(c["name"])
        c["judged"] = guess is not None
        try:
            ok = guess["single_solid_object"] is True and sum(guess["middle_cm"]) / 2 / 100 <= GRIPPER_MAX_WIDTH_M
            c["sol_guess_cm"] = [guess["smallest_cm"], guess["middle_cm"], guess["largest_cm"]]
        except (TypeError, KeyError):
            ok = False
        c["kept"] = bool(ok)
        kept += [c] if ok else []
    by_source = lambda rows: dict(collections.Counter(r["source"] for r in rows))      # noqa: E731
    out = dict(name="name_pool_v5", rule="see scenespec/tasks/build_name_pool_v5.py", filter_model=f"openai: {args.model}", usd_filter=round(spent[0], 2),
               counts=dict(candidates=len(candidates), candidates_by_source=by_source(candidates), judged=sum(c["judged"] for c in candidates), kept=len(kept), kept_by_source=by_source(kept),
                           kept_multi_word=sum(" " in c["phrase"] for c in kept)), dropped_before_the_filter=dict(dropped.most_common()),
               examples_50_random=[c["phrase"] for c in random.Random(20261202).sample(kept, min(50, len(kept)))], names=candidates)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "names"}, indent=1))


if __name__ == "__main__":
    main()
