"""Held-out set v1, step 1: the names. Free; nothing is asked of any model.

Candidates: every entry of the two earlier pools that passed the pool's own object filter, whatever happened to it
afterwards (frequency floor, everyday and weapon questions, auto labels, reviews, training use):
- name_pool_v5_trimmed.json, entries with kept true (one solid object, guessed middle size at most 7.5 cm);
- name_pool_v6.json, entries with one_hand_object true.
One entry per name; the v5 entry wins. Removed: every name with a row in the v3u training set or in the second
adapter of the three-way vote (sft_v6b); every object name of dev, dev2, test and the fresh set (all 40 drawn
names, kept or dropped); any name that shares a head word or a WordNet noun synset with one of those; a name the
task parser cannot read in a sentence. Then 200 are drawn with random.Random(20261204).sample over the remaining
names sorted by name; if fewer than 200 remain, all are taken. Eval files are read for object names only.

    python -m scenespec.tasks.build_heldout_v1_names --wordnet ~/Documents/Halo-Competition/external_lists/wn31/dict/data.noun --out scenespec/data/heldout_v1_names.json
"""
import argparse
import collections
import json
import random
from pathlib import Path

from scenespec.large_files import ensure
from scenespec.sizes.review_auto_v5 import sentence_phrase
from scenespec.tasks.build_name_pool_v10 import read_wordnet, shares
from scenespec.tasks.parse import head_noun, parse

DATA = Path(__file__).parents[1] / "data"
SEED, WANTED = 20261204, 200


def prompt_names(file):
    """Object names of a training file, read from the "Object to move" line of each prompt."""
    names = set()
    for line in ensure(DATA / file).read_text().splitlines():
        user = json.loads(line)["prompt"][0]["content"]
        phrase = next(row.split(":", 1)[1].strip() for row in user.splitlines() if row.lower().startswith("object to move"))
        names.add(head_noun(phrase.split(" (")[0]))
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wordnet", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    _, lemmas = read_wordnet(Path(args.wordnet).expanduser())
    pool = {}
    for c in json.loads((DATA / "name_pool_v5_trimmed.json").read_text())["names"]:
        if c["kept"]:
            pool.setdefault(c["name"], dict(name=c["name"], phrase=c["phrase"], source=c["source"], definition=c["definition"], pool="v5"))
    for c in json.loads((DATA / "name_pool_v6.json").read_text())["names"]:
        if c["one_hand_object"]:
            pool.setdefault(c["name"], dict(name=c["name"], phrase=c["phrase"], source=c["source"], definition=c["definition"], pool="v6"))
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    second = prompt_names("sft_v6b.jsonl") - trained
    evals = set()
    for file in ("dev_v0.jsonl", "dev2_v0.jsonl", "test_v0.jsonl"):          # object names only
        evals |= {json.loads(line)["object_name"] for line in (DATA / file).read_text().splitlines() if line.strip()}
    fresh = set(json.loads((DATA / "fresh_v0_names.json").read_text())["names"])
    blocked = trained | second | evals | fresh
    removed, left = collections.Counter(), []
    for name in sorted(pool):
        c = pool[name]
        if name in trained:
            why = "v3u training name"
        elif name in second:
            why = "training name of the vote's second adapter"
        elif name in evals:
            why = "dev, dev2 or test object name"
        elif name in fresh:
            why = "fresh set name"
        else:
            close = shares(name, c["phrase"], blocked, lemmas)
            wording = sentence_phrase(c["phrase"], name)
            read = parse(f"put the {wording} in the bowl")
            why = ("shares a head word with one of those" if close and "synset" not in close else "shares a WordNet synset with one of those" if close
                   else "the task parser cannot read it" if not (read.ok and read.object == name) else None)
            c["wording"] = wording
        if why:
            removed[why] += 1
        else:
            left.append(c)
    drawn = sorted(random.Random(SEED).sample([c["name"] for c in left], min(WANTED, len(left))))
    by_name = {c["name"]: c for c in left}
    out = dict(name="heldout_v1_names", rule="scenespec/tasks/build_heldout_v1_names.py", seed=SEED,
               counts=dict(pool_v5_passed_filter=sum(c["pool"] == "v5" for c in pool.values()), pool_v6_added=sum(c["pool"] == "v6" for c in pool.values()), candidates=len(pool), removed=dict(removed.most_common()),
                           remaining=len(left), drawn=len(drawn), drawn_by_pool=dict(collections.Counter(by_name[n]["pool"] for n in drawn)), drawn_by_source=dict(collections.Counter(by_name[n]["source"] for n in drawn))),
               names=[by_name[n] for n in drawn])
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"], indent=1))
    print(drawn)


if __name__ == "__main__":
    main()
