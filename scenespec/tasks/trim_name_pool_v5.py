"""Extend the v5 name pool with the THINGS concept list and trim it to everyday objects. Paid: OpenAI calls.

A name is kept only if it passes all of:
1. the earlier filter (gpt-6.2-sol: a single solid object whose guessed middle size is at most 7.5 cm);
2. a word-frequency floor: the name (the head noun) is among the 50,000 most frequent words of the OpenSubtitles
   2018 English list (hermitdave/FrequencyWords, en_50k.txt);
3. a second question to gpt-6.2-sol: is this an everyday household, kitchen, office, food, toy or tool item a
   person might ask a robot to pick up, and not a weapon.
The exclusion rule against dev, second-dev, test and held-out names is the one of build_name_pool_v5.

    python -m scenespec.tasks.trim_name_pool_v5 --pool scenespec/data/name_pool_v5.json --things <things tsv> --frequency <en_50k.txt> --model gpt-6.2-sol --max_dollars 9 --out scenespec/data/name_pool_v5_trimmed.json
"""
import argparse
import collections
import csv
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.sizes.read_pages import ask
from scenespec.tasks import parse as P
from scenespec.tasks.build_lvis_names import BATCH, PROMPT
from scenespec.tasks.build_name_pool import DATA, blocked_names, why_dropped

WORD = re.compile(r"^[a-z][a-z' -]*[a-z]$")
EVERYDAY = """For each named thing below, answer two questions.
- everyday_item: is it an everyday household, kitchen, office, food, toy or tool item that a person might ask a home or lab robot to pick up from a table?
- weapon: is it a weapon or ammunition?

Answer with one JSON object: {{"items": [{{"name": "...", "everyday_item": true or false, "weapon": true or false}}]}}
with one entry per name, in the same order.

{names}"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("pool", "things", "frequency", "model", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--max_dollars", type=float, required=True)
    args = ap.parse_args()
    key = os.environ["OPENAI_API_KEY"]
    pool = json.loads(Path(args.pool).read_text())
    by_name = {c["name"]: c for c in pool["names"]}
    rank = {line.split()[0]: k + 1 for k, line in enumerate(Path(args.frequency).read_text().splitlines()) if line.strip()}
    referenced = set(json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["objects"])
    blocked = blocked_names() | set(json.loads((DATA / "names_v3_split.json").read_text())["held_out"])
    reviewed = set()
    for file in ("sizes_names_v3_review.csv", "sizes_names_v3_lvis_review.csv", "sizes_names_v3_ycb_review.csv"):
        with open(DATA / file, newline="") as f:
            reviewed |= {row["name"].lower() for row in csv.DictReader(f)}
    things_dropped, fresh = collections.Counter(), []
    with open(args.things, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            phrase = re.sub(r"\s+", " ", row["Word"].lower()).strip()
            if not WORD.match(phrase) or len(phrase.split()) > 3:
                things_dropped["not a plain phrase of one to three words"] += 1
                continue
            name = P.head_noun(phrase)
            reason = "already reviewed for v3" if name in reviewed else why_dropped(name, blocked, referenced)
            if reason:
                things_dropped[reason.split(" '")[0]] += 1
            elif name in by_name:
                by_name[name].setdefault("also_in", []).append("things")
            elif phrase != name and any(c["name"] == name for c in fresh):
                things_dropped["head noun shared by several multi-word phrases only"] += 1
            else:
                fresh.append(dict(name=name, phrase=phrase, source="things", definition=row["Definition (from WordNet, Google, or Wikipedia)"], also_in=[]))
    lock, spent = threading.Lock(), [0.0]

    def batches(rows, prompt, keys):
        """Ask in batches; {name: answer item} for the rows the model answered in order."""
        got = {}

        def one(batch):
            with lock:
                if spent[0] >= args.max_dollars:
                    return
            try:
                answer, usage = ask(key, args.model, prompt.format(names="\n".join(f"- {c['phrase']}: {c.get('definition') or 'the everyday object of this name'}" for c in batch)))
                items = json.loads(answer)["items"]
            except (RuntimeError, ValueError, KeyError):
                return
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            with lock:
                spent[0] += ((usage["prompt_tokens"] - cached) * 2 + cached * 0.2 + usage["completion_tokens"] * 10) / 1e6
                for c, item in zip(batch, items):
                    if isinstance(item, dict) and str(item.get("name", "")).lower() == c["phrase"] and all(k in item for k in keys):
                        got[c["name"]] = item

        with ThreadPoolExecutor(8) as workers:
            list(workers.map(one, [rows[k: k + BATCH] for k in range(0, len(rows), BATCH)]))
        return got

    first = batches(fresh, PROMPT, ("single_solid_object", "middle_cm"))
    for c in fresh:
        guess = first.get(c["name"])
        c["judged"] = guess is not None
        try:
            c["kept"] = guess["single_solid_object"] is True and sum(guess["middle_cm"]) / 2 / 100 <= GRIPPER_MAX_WIDTH_M
            c["sol_guess_cm"] = [guess["smallest_cm"], guess["middle_cm"], guess["largest_cm"]]
        except (TypeError, KeyError):
            c["kept"] = False
    everything = pool["names"] + fresh
    passed_first = [c for c in everything if c.get("kept")]
    frequent = [c for c in passed_first if c["name"] in rank]
    second = batches(frequent, EVERYDAY, ("everyday_item", "weapon"))
    final = []
    for c in everything:
        c["frequency_rank"] = rank.get(c["name"])
        answer = second.get(c["name"])
        c["everyday_item"], c["weapon"] = (answer or {}).get("everyday_item"), (answer or {}).get("weapon")
        c["final"] = bool(c.get("kept") and c["frequency_rank"] and answer and answer["everyday_item"] is True and answer["weapon"] is False)
        final += [c] if c["final"] else []
    sources = lambda rows: dict(collections.Counter(c["source"] for c in rows).most_common())      # noqa: E731
    out = dict(name="name_pool_v5_trimmed", rule="see scenespec/tasks/trim_name_pool_v5.py", filter_model=f"openai: {args.model}", usd=round(spent[0], 2),
               frequency_floor="the name is among the 50,000 most frequent words of the OpenSubtitles 2018 English list (hermitdave/FrequencyWords en_50k.txt)",
               counts=dict(things_concepts_new_to_the_pool=len(fresh), things_dropped_by_the_exclusion_rule=dict(things_dropped.most_common()), candidates=len(everything),
                           pass_first_filter=len(passed_first), and_frequency_floor=len(frequent), asked_second_question=len(second), final=len(final), final_by_source=sources(final),
                           final_also_in_things=sum("things" in c.get("also_in", []) or c["source"] == "things" for c in final), final_multi_word=sum(" " in c["phrase"] for c in final),
                           dropped_at_second_question=dict(not_everyday=sum(1 for c in frequent if c["everyday_item"] is False), weapon=sum(1 for c in frequent if c["weapon"] is True),
                                                           not_answered=sum(1 for c in frequent if c["everyday_item"] is None))),
               examples_50_random=[c["phrase"] for c in random.Random(20261203).sample(final, min(50, len(final)))], names=everything)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "names"}, indent=1))


if __name__ == "__main__":
    main()
