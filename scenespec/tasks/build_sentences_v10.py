"""Broad name set v10, step 5, and the fresh set's sentences: three task sentences per name. Paid: one OpenAI call
per 25 sentences for the new wording, cached outside the repo.

Two sentences per name are real training sentences with the name's phrase swapped in (as for v5), each with a
different target and relation from the training target list, and only where the target can hold the object by
its size range. The third is such a sentence rewritten by the teacher in a new form (a question, a polite
request, a passive, another verb) with the object phrase, the target phrase and the relation kept; a rewrite
that fails the rule check is asked again once, then a fixed template is used.
No sentence may equal a dev, dev2 or test sentence once the object phrase is replaced by a placeholder: donor
sentences with such a twin are not used, and a rewrite with one is dropped. Eval sentences are read as text only.

    python -m scenespec.tasks.build_sentences_v10 train --cache ~/Documents/Halo-Competition/broad_v10 --out scenespec/data/broad_v10_tasks.jsonl
    python -m scenespec.tasks.build_sentences_v10 fresh --cache ~/Documents/Halo-Competition/broad_v10 --out scenespec/data/fresh_v0.jsonl
"""
import argparse
import collections
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.analysis.overlap_audit import blank, clean
from scenespec.tasks.build_swaps import can_hold, order
from scenespec.tasks.parse import head_noun, parse
from scenespec.teacher.paid import OverCap, chat

DATA = Path(__file__).parents[1] / "data"
MODEL, PER_NAME, BATCH = "gpt-6.2-sol", 3, 25
RELATION_WORDS = {"in": ("inside of", "inside", "into", "in"), "on": ("on top of", "onto", "on")}
TEMPLATES = ("could you put the {object} {word} the {target}, please?", "the {object} should be placed {word} the {target}", "please set the {object} {word} the {target}")
PROMPT = """Rewrite each robot instruction below in a different sentence form. Use a mix of forms across the list: a question, a polite request, a passive sentence, or a different verb.

Rules for every rewrite:
- Keep the object phrase and the target phrase word for word, each with "the" in front.
- Keep the relation: for "in", the words in, into or inside come right before "the <target phrase>"; for "on", the words on, onto or on top of.
- One sentence, lowercase, about that one object and that one target only. Add no other object, place or step.

Answer with one JSON object: {{"items": [{{"id": "...", "sentence": "..."}}]}} with one entry per instruction.

{items}"""


def rule_ok(sentence, task):
    """Both phrases are in the sentence word for word and the relation word sits right before the target."""
    text, contract = clean(sentence), task["contract"]
    words = "|".join(RELATION_WORDS[contract["relation"]])
    other = "|".join(RELATION_WORDS["on" if contract["relation"] == "in" else "in"])
    return (re.search(rf"\bthe {re.escape(contract['object'])}\b", text) is not None and re.search(rf"\b(?:{words}) the {re.escape(contract['target'])}\b", text) is not None
            and re.search(rf"\b(?:{other}) the {re.escape(contract['target'])}\b", text) is None)


def swapped(name, wording, object_ref, targets, donors, per_name):
    """Up to `per_name` swapped tasks for one name, one per (target, relation) in turn (the v5 picker)."""
    by_slot = collections.defaultdict(list)
    for donor in sorted(donors, key=lambda d: order(name + d["id"])):
        phrase = donor["contract"]["object"]
        if donor["text"].count(phrase) != 1 or not can_hold(object_ref, targets[donor["target_name"]], donor["contract"]["relation"]):
            continue
        text = donor["text"].replace(phrase, wording)
        parsed = parse(text)
        if parsed.ok and parsed.object == head_noun(wording) and parsed.object_phrase == wording and parsed.target == donor["target_name"]:
            by_slot[(donor["target_name"], donor["contract"]["relation"])].append((text, donor, parsed))
    slots, out, seen = sorted(by_slot, key=lambda slot: order(name + "|".join(slot))), [], set()
    while len(out) < per_name and any(by_slot[s] for s in slots):
        for slot in slots:
            if len(out) < per_name and by_slot[slot]:
                text, donor, parsed = by_slot[slot].pop(0)
                if text not in seen:
                    seen.add(text)
                    out.append(dict(text=text, contract=dict(object=parsed.object_phrase, target=parsed.target_phrase, relation=parsed.relation), object_name=name, target_name=parsed.target,
                                    synthetic=True, swapped_from=donor["id"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set", choices=("train", "fresh"))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", default="")
    ap.add_argument("--cap", type=float, default=0.0)
    args = ap.parse_args()
    budget, cap = (args.budget or ("part7" if args.set == "train" else "part8")), (args.cap or (750.0 if args.set == "train" else 40.0))
    targets = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["targets"]
    pool = json.loads((DATA / "broad_v10_names.json").read_text())
    if args.set == "train":
        refs = json.loads((DATA / "broad_v10_sizes_filter.json").read_text())["objects"]
        names = [(name, ref["phrase"], ref) for name, ref in sorted(refs.items())]
        prefix, extra = "train_v10", dict(bucket="train", evidence="auto_label_v10", confidence="auto")
    else:          # the fresh names have no label: the filter's guessed sizes only decide which targets could hold them
        names = [(c["name"], c["phrase"], dict(low=[c["guess_cm"][k][0] / 100 for k in range(3)])) for c in pool["names"] if c["role"] == "fresh_held_out"]
        prefix, extra = "fresh_v0", dict(bucket="eval_unseen_object")
    eval_tasks = [json.loads(line) for file in ("dev_v0.jsonl", "dev2_v0.jsonl", "test_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]      # text and names only
    eval_blanks, eval_exact = {blank(t) for t in eval_tasks} - {None}, {clean(t["text"]) for t in eval_tasks}
    donors = [json.loads(line) for line in (DATA / "train_v1.jsonl").read_text().splitlines() if line.strip()]
    usable = [d for d in donors if blank(d) not in eval_blanks and d["target_name"] in targets]
    tasks, short = [], {}
    for name, wording, ref in names:
        made = swapped(name, wording, ref, targets, usable, PER_NAME)
        if len(made) < PER_NAME:
            short[name] = len(made)
        tasks += [dict(id=f"{prefix}_{name.replace(' ', '_')}_{k:02d}", **task, **extra, new_wording=False) for k, task in enumerate(made)]
    to_rewrite = [t for t in tasks if t["id"].endswith(f"_{PER_NAME - 1:02d}")]          # the third sentence of each name
    cache_file = Path(args.cache).expanduser() / f"rewrites_{args.set}.jsonl"
    done = {}
    if cache_file.exists():
        for line in cache_file.read_text().splitlines():
            row = json.loads(line)
            done[row["id"]] = row["sentence"]
    lock = threading.Lock()

    def one(batch):
        try:
            text, _ = chat(MODEL, PROMPT.format(items="\n".join(json.dumps(dict(id=t["id"], instruction=t["text"], object=t["contract"]["object"], target=t["contract"]["target"], relation=t["contract"]["relation"])) for t in batch)),
                           budget, cap, max_tokens=8000)
            answers = {i["id"]: str(i["sentence"]) for i in json.loads(text)["items"]}
        except OverCap as error:
            print("cap:", error)
            return
        except (RuntimeError, ValueError, KeyError, TypeError) as error:
            print("failed batch:", str(error)[:160])
            return
        with lock, cache_file.open("a") as f:
            for t in batch:
                sentence = answers.get(t["id"])
                if sentence and rule_ok(sentence, t) and clean(sentence) != clean(t["text"]):
                    done[t["id"]] = clean(sentence)
                    f.write(json.dumps(dict(id=t["id"], sentence=done[t["id"]])) + "\n")

    stats = collections.Counter()
    for attempt in range(2):          # a rewrite that fails the rule check is asked once more
        todo = [t for t in to_rewrite if t["id"] not in done]
        stats[f"asked_in_round_{attempt + 1}"] = len(todo)
        with ThreadPoolExecutor(8) as pool_:
            list(pool_.map(one, [todo[k: k + BATCH] for k in range(0, len(todo), BATCH)]))
    out = []
    for t in tasks:
        if t in to_rewrite:
            sentence = done.get(t["id"])
            if sentence is None:
                word = RELATION_WORDS[t["contract"]["relation"]][-1]
                sentence = TEMPLATES[int(order(t["id"]), 16) % len(TEMPLATES)].format(object=t["contract"]["object"], target=t["contract"]["target"], word=word)
                stats["template_used"] += 1
            else:
                stats["teacher_rewrite"] += 1
            t = dict(t, text=sentence, new_wording=True, rewritten_from=t["text"], parser_reads_it=parse(sentence).ok)
        twin = clean(t["text"]) in eval_exact or blank(t) in eval_blanks
        stats["dropped_for_an_eval_twin"] += twin
        if not twin:
            out.append(t)
    Path(args.out).write_text("".join(json.dumps(t) + "\n" for t in out))
    per_name = collections.Counter(t["object_name"] for t in out)
    print(json.dumps(dict(names=len(names), donors=len(donors), donors_without_an_eval_twin=len(usable), tasks=len(out), names_with_three=sum(n == 3 for n in per_name.values()), names_with_fewer=len(names) - sum(n == 3 for n in per_name.values()),
                          names_with_none=len(names) - len(per_name), short_before_rewrite=len(short), new_wording=sum(t["new_wording"] for t in out), new_wording_the_parser_reads=sum(bool(t.get("parser_reads_it")) for t in out),
                          targets=len({t["target_name"] for t in out}), relations=dict(collections.Counter(t["contract"]["relation"] for t in out)), **stats)))


if __name__ == "__main__":
    main()
