"""The vocabulary of the web size table, chosen blind: every object name in LVIS v1, THINGS and the Open Images
boxable classes that passes the graspable filter. Dev, dev2 and test names are neither used nor removed. Paid: one
OpenAI call per 25 names; answers are cached.

The filter is the one of the LVIS list (scenespec/tasks/build_lvis_names.py): gpt-6.2-sol must say a typical one is
a single solid object, and the middle of its guessed middle extent must be at most the gripper's opening. The
guessed sizes are kept as a guess only; they never enter the table.

    python -m scenespec.sizes.web_vocab --lists ~/Documents/Halo-Competition/external_lists --model gpt-6.2-sol --cache <file outside the repo> --out scenespec/data/web_size_vocab_v0.json
"""
import argparse
import csv
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.sizes.read_pages import ask
from scenespec.tasks.build_lvis_names import BATCH, PROMPT
from scenespec.tasks.build_name_pool_v5 import lvis, open_images

USD_PER_M = (2.0, 10.0)          # input, output


def things(path):
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            yield row["Word"].lower(), row["Definition (from WordNet, Google, or Wikipedia)"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("lists", "model", "cache", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    lists = Path(args.lists).expanduser()
    candidates = {}
    for source, rows in (("lvis", lvis(lists / "lvis_v1_categories.txt")), ("things", things(lists / "things_concepts.tsv")), ("open_images", open_images(lists / "class-descriptions-boxable.csv"))):
        for phrase, definition in rows:
            entry = candidates.setdefault(phrase, dict(name=phrase, definition=definition, sources=[]))
            entry["sources"] += [source] if source not in entry["sources"] else []
            entry["definition"] = entry["definition"] or definition
    cache = Path(args.cache).expanduser()
    judged = {json.loads(line)["name"]: json.loads(line) for line in cache.read_text().splitlines()} if cache.exists() else {}
    todo = [c for c in candidates.values() if c["name"] not in judged]
    key, lock, usd = os.environ["OPENAI_API_KEY"], threading.Lock(), [0.0]

    def judge(batch):
        try:
            answer, usage = ask(key, args.model, PROMPT.format(names="\n".join(f"- {c['name']}: {c['definition']}" for c in batch)))
            items = {item["name"]: item for item in json.loads(answer)["items"]}
        except (RuntimeError, ValueError, KeyError, TypeError) as error:
            print("failed batch:", str(error)[:200])
            return
        with lock:
            usd[0] += (usage["prompt_tokens"] * USD_PER_M[0] + usage["completion_tokens"] * USD_PER_M[1]) / 1e6
            with cache.open("a") as f:
                for c in batch:
                    if c["name"] in items:
                        judged[c["name"]] = dict(name=c["name"], sol=items[c["name"]])
                        f.write(json.dumps(judged[c["name"]]) + "\n")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(judge, [todo[k: k + BATCH] for k in range(0, len(todo), BATCH)]))
    kept = []
    for c in sorted(candidates.values(), key=lambda c: c["name"]):
        guess = (judged.get(c["name"]) or {}).get("sol")
        middle = guess.get("middle_cm") if isinstance(guess, dict) else None
        ok = bool(guess) and guess.get("single_solid_object") is True and isinstance(middle, list) and len(middle) == 2 and all(isinstance(v, (int, float)) for v in middle) and sum(middle) / 2 / 100 <= GRIPPER_MAX_WIDTH_M
        if ok:
            kept.append(dict(name=c["name"], sources=c["sources"], definition=c["definition"]))
    count = lambda rows, source: sum(source in c["sources"] for c in rows)      # noqa: E731
    out = dict(name="web_size_vocab_v0", rule="Every LVIS v1, THINGS and Open Images boxable name that passes the graspable filter. Chosen blind: dev, dev2 and test names are neither used nor removed.",
               filter_model=f"openai: {args.model}", usd_this_run=round(usd[0], 2),
               counts=dict(candidates=len(candidates), candidates_by_source={s: count(candidates.values(), s) for s in ("lvis", "things", "open_images")}, judged=sum(c in judged for c in candidates),
                           kept=len(kept), kept_by_source={s: count(kept, s) for s in ("lvis", "things", "open_images")}, kept_one_word=sum(" " not in c["name"] for c in kept),
                           distinct_last_words=len({c["name"].split()[-1] for c in kept})),
               names=kept)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(out["counts"], usd_this_run=out["usd_this_run"])))


if __name__ == "__main__":
    main()
