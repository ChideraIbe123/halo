"""Second name pool (v6), labels only. Paid: one OpenAI call per 25 names for the sense question.

Candidates:
a. names that passed the first filter of the v5 pool and were cut by its frequency floor (the floor is lifted);
b. two-word names from THINGS, LVIS and Open Images, the whole phrase as the name, whose last word is not
   already a training name.
Every candidate carries the definition of its source list (Open Images has none: WordNet's first noun sense of
the phrase is used, and the phrase is dropped when WordNet lacks it). A candidate is dropped when a word of its
phrase is a held-out object name of dev, dev2 or test or its plural, or ends in one. The teacher then answers
the sense question with the definition; only a yes stays.

    python -m scenespec.tasks.build_name_pool_v6 --lists ~/Documents/Halo-Competition/external_lists --model gpt-6.2-sol --max_dollars 5 --out scenespec/data/name_pool_v6.json
"""
import argparse
import collections
import csv
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.sizes.read_pages import ask
from scenespec.sizes.review_auto_v5 import held_out_names
from scenespec.tasks import parse as P
from scenespec.tasks.build_name_pool import DATA
from scenespec.tasks.build_name_pool_v5 import lvis, open_images

BATCH = 25
WORD = re.compile(r"^[a-z][a-z' -]*[a-z]$")
SENSE = """For each named thing below, with its definition, answer one question about the thing in that sense:
Could a person say "pick up the X" and mean one solid object that fits in one hand?

The answer must be false for: a part fixed to something bigger; a substance or loose food; a dish; a class of things rather than one kind of thing; a word that mostly means something else; a weapon or ammunition; an adult item.

Answer with one JSON object: {{"items": [{{"name": "...", "one_hand_object": true or false}}]}}
with one entry per name, in the same order.

{names}"""


def wordnet_glosses(path):
    """{lemma with spaces: gloss of its first listed noun sense} from WordNet's data.noun."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("  "):
            continue
        head, _, gloss = line.partition(" | ")
        parts = head.split()
        for k in range(int(parts[3], 16)):
            out.setdefault(parts[4 + 2 * k].replace("_", " ").lower(), gloss.split(";")[0].strip())
    return out


def held_out_reason(phrase, held):
    words = phrase.replace("-", " ").split()
    for h in sorted(held):
        if any(w in (h, h + "s", h + "es") for w in words):
            return f"a word of the phrase is the held-out name {h}"
        if len(h) >= 3 and any(w != h and w.endswith((h, h + "s", h + "es")) for w in words):
            return f"a word of the phrase ends in the held-out name {h}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("lists", "model", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--max_dollars", type=float, required=True)
    ap.add_argument("--dry", action="store_true", help="count candidates and stop before the paid question")
    args = ap.parse_args()
    lists = Path(args.lists).expanduser()
    held = held_out_names()
    training = set(json.loads((DATA / "sft_v3u_lookup.json").read_text())["objects"]) | set(json.loads((DATA / "sizes_auto_v5.json").read_text())["objects"])
    with open(DATA / "sizes_auto_v5_review.csv", newline="") as f:
        reviewed_v5 = {row["name"] for row in csv.DictReader(f)}
    dropped, candidates, seen = collections.Counter(), [], set()

    def offer(name, phrase, source, definition, part):
        definition = re.sub(r"\s+", " ", definition or "").strip()[:200]
        reason = ("no definition" if not definition else "seen already" if name in seen else "hand-reviewed for v5 already" if name in reviewed_v5
                  else "the task parser cannot read it" if not P.parse(f"put the {phrase} in the bowl").ok or P.head_noun(phrase) != phrase.split()[-1] else held_out_reason(phrase, held))
        if reason:
            dropped[f"{part}: {reason.split(' name ')[0]}"] += 1
            return
        seen.add(name)
        candidates.append(dict(name=name, phrase=phrase, source=source, definition=definition, part=part))

    for c in json.loads((DATA / "name_pool_v5_trimmed.json").read_text())["names"]:
        if c["kept"] and c["frequency_rank"] is None:
            offer(c["name"], c["phrase"], c["source"], c["definition"], "a")
    glosses = wordnet_glosses(lists / "wn31" / "dict" / "data.noun")
    two_word = []
    with open(lists / "things_concepts.tsv", newline="") as f:
        two_word += [(re.sub(r"\s+", " ", row["Word"].lower()).strip(), "things", row["Definition (from WordNet, Google, or Wikipedia)"]) for row in csv.DictReader(f, delimiter="\t")]
    two_word += [(phrase, "lvis", definition) for phrase, definition in lvis(lists / "lvis_v1_categories.txt")]
    two_word += [(phrase, "open_images", glosses.get(phrase, "")) for phrase, _ in open_images(lists / "class-descriptions-boxable.csv")]
    for phrase, source, definition in two_word:
        if len(phrase.split()) != 2 or not WORD.match(phrase):
            continue
        if phrase.split()[-1] in training:
            dropped["b: last word is a training name"] += 1
            continue
        offer(phrase, phrase, source, definition, "b")
    counts = dict(candidates=len(candidates), by_part=dict(collections.Counter(c["part"] for c in candidates)), by_source=dict(collections.Counter(c["source"] for c in candidates)), dropped=dict(dropped.most_common()))
    print(json.dumps(counts, indent=1))
    if args.dry:
        print([c["phrase"] for c in candidates if c["part"] == "b"][:80])
        return
    key, lock, spent, got = os.environ["OPENAI_API_KEY"], threading.Lock(), [0.0], {}

    def one(batch):
        with lock:
            if spent[0] >= args.max_dollars:
                return
        try:
            answer, usage = ask(key, args.model, SENSE.format(names="\n".join(f"- {c['phrase']}: {c['definition']}" for c in batch)))
            items = json.loads(answer)["items"]
        except (RuntimeError, ValueError, KeyError):
            return
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        with lock:
            spent[0] += ((usage["prompt_tokens"] - cached) * 2 + cached * 0.2 + usage["completion_tokens"] * 10) / 1e6
            for c, item in zip(batch, items):
                if isinstance(item, dict) and str(item.get("name", "")).lower() == c["phrase"] and isinstance(item.get("one_hand_object"), bool):
                    got[c["name"]] = item["one_hand_object"]

    for _ in range(2):          # a second round for batches that came back unreadable
        todo = [c for c in candidates if c["name"] not in got]
        with ThreadPoolExecutor(8) as workers:
            list(workers.map(one, [todo[k: k + BATCH] for k in range(0, len(todo), BATCH)]))
    for c in candidates:
        c["one_hand_object"] = got.get(c["name"])
    counts.update(answered=len(got), yes=sum(v is True for v in got.values()), no=sum(v is False for v in got.values()), usd=round(spent[0], 2),
                  yes_by_part=dict(collections.Counter(c["part"] for c in candidates if c["one_hand_object"])))
    Path(args.out).write_text(json.dumps(dict(name="name_pool_v6", rule="see scenespec/tasks/build_name_pool_v6.py", sense_question=SENSE, filter_model=f"openai: {args.model}", counts=counts, names=candidates), indent=1) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
