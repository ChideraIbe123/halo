"""Broad name set v10, steps 1 and 2: candidate names, the keep filter, the removal of held-out names, and the 40
names held out at random for a fresh eval set. Paid: OpenAI calls for the room-and-use lists and for the filter;
answers are cached outside the repo.

Candidates, in source order: LVIS v1, THINGS, the Open Images boxable classes, WordNet 3.1 nouns under artifact
and food, then lists the teacher writes by room and use. Two kinds of name:
- keyed by head noun (as v5): the NAME is the phrase's head noun, which the task parser keys an object by; one
  entry per head noun, a one-word candidate first, then the earlier source.
- keyed by phrase: a phrase of two or three words whose head noun is already a training name ("pocket knife"),
  or is shared by several such phrases. The NAME is the whole phrase. The checker keys an eval task by its head
  noun, so such a name's label is also compared with its head noun's reviewed range and the result is recorded.
Removed before the filter: every object name of dev, dev2 and test and of the split's held-out lists, any name
that shares a head word with one (the name or a word of its phrase is that name, its plural, or ends in it) or a
WordNet noun synset with one; names that already have a size reference (reviewed or the v5 auto ranges); names
the task parser rules out.
Filter (the teacher, with the definition): one solid thing that keeps its shape, that a tabletop arm with a
7.5 cm gripper could pick up, every extent of a typical one between 0.5 and 30 cm and its middle extent at most
7.5 cm. The guessed sizes are kept as a guess only. Then the sense question of the v6 pool: could a person say
"pick up the X" and mean one solid object that fits in one hand; only a yes stays.
Hold-out: 40 kept names keyed by head noun, drawn with a fixed seed. They, and every kept name that shares a
head word or a synset with one of them, get no label and no training row.

    python -m scenespec.tasks.build_name_pool_v10 --lists ~/Documents/Halo-Competition/external_lists --cache ~/Documents/Halo-Competition/broad_v10 --out scenespec/data/broad_v10_names.json
"""
import argparse
import collections
import csv
import json
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.teacher.paid import OverCap, chat
from scenespec.sizes.review_auto_v5 import held_out_names
from scenespec.tasks import parse as P

DATA = Path(__file__).parents[1] / "data"
MODEL, BUDGET, CAP = "gpt-6.2-sol", "part7", 750.0
SOURCES = ("lvis", "things", "open_images", "wordnet", "teacher_lists")
WORD = re.compile(r"^[a-z][a-z' -]*[a-z]$")
SEED, HOLD_OUT, BATCH = 20261203, 40, 25
# Words that are not one nameable thing (the list of build_name_pool.py, kept here so this module needs no pyarrow).
NOT_ONE_THING = frozenset("""cylinder square circle triangle rectangle sphere disk disc cube shape block figure
fruit vegetable tool utensil cutlery snack drink food toy gadget substance vessel garbage trash liquid water sauce salt
metal foam plastic wood wooden glass paper rubber purple yellow green blue red orange white black pink brown grey gray silver
pack package cover head core blob slice maker holder driver other another item lying neatly horizontally vertically
robot gripper hand arm object objects thing things stuff piece pieces part parts side end top bottom lid""".split())
ROOMS = """kitchen drawer; kitchen counter gadgets; baking tools; pantry packaged foods; fridge solid foods; fruit bowl; vegetable basket; bakery and pastry items; candy and sweets; snack foods;
dining table; bar and cocktail tools; coffee and tea accessories; picnic basket; bathroom shelf; toiletries and travel kit; makeup bag; hair care tools; first aid kit; medicine cabinet;
office desk; stationery; school pencil case; art and craft supplies; sewing kit; knitting and needlework; toolbox hand tools; garage hardware and fasteners; electrical and electronics parts drawer; plumbing small parts;
phone and computer accessories; audio and camera accessories; toy box; building toys and game pieces; board game and card game pieces; baby items; pet supplies; garden shed small tools; camping and hiking gear; fishing tackle box;
sports small equipment; gym bag; music small instruments and accessories; science lab bench; medical clinic small instruments; dental care; jewelry box; pocket and wallet items; keys locks and small security items; laundry room;
cleaning supplies; shoe care kit; car glovebox; bicycle repair kit; workshop measuring tools; kitchen measuring and timing tools; party supplies; holiday decorations small; souvenirs and desk ornaments; smoking and candle accessories;
breakfast table; lunch box; spice rack containers and whole spices; nuts dried fruit and seeds, as single pieces; cheese and deli items as single pieces; seafood and shellfish as single pieces; sushi and dumplings as single pieces; cookies biscuits and crackers; chocolate and confectionery bars; asian kitchen tools;
woodworking bench; metalworking and machinist tools; soldering and electronics bench; 3d printing and model making; painting and decorating tools; drawing and calligraphy tools; bookbinding and paper crafts; jewelry making tools and findings; watch repair; optical and eyewear items;
hotel room amenities; restaurant table items; hospital bedside; veterinary clinic; hair salon; nail salon; laboratory glassware and plasticware small; chemistry set; microscope and optics accessories; classroom teaching aids small;
tabletop role-playing and miniature gaming; puzzles and brain teasers; magic tricks props; coin and stamp collecting; model railway and slot cars small parts; drone and rc hobby parts; golf accessories; tennis badminton and table tennis accessories; climbing and sailing small hardware; household batteries bulbs and fuses"""
LIST_PROMPT = """List 150 different everyday things found in or used for: {room}.

Each must be ONE solid thing that keeps its shape, small enough for a small robot arm to pick up from a table with a two-finger gripper (roughly a few millimetres to 30 cm, and narrow enough to grip, about 7 cm or less across one side). No liquids, powders, cloth or clothing, no sets or piles, no furniture or fixed parts, no living things.
Name each with a common noun of one or two words, lowercase, singular, as a person would say it ("garlic press", "paper clip", "thimble"). Prefer the specific name to the general one. Add a definition of at most 12 words.

Answer with one JSON object: {{"items": [{{"name": "...", "definition": "..."}}]}}"""
SENSE = """For each named thing below, with its definition, answer one question about the thing in that sense:
Could a person say "pick up the X" and mean one solid object that fits in one hand?

The answer must be false for: a part fixed to something bigger; a substance or loose food; a dish; a class of things rather than one kind of thing; a word that mostly means something else; a weapon or ammunition; an adult item.

Answer with one JSON object: {{"items": [{{"name": "...", "one_hand_object": true or false}}]}}
with one entry per name, in the same order.

{names}"""
FILTER_PROMPT = """For each named thing below, with its definition, judge a typical one and guess its size.

Answer with one JSON object: {{"items": [{{"name": "...", "single_solid_object": true or false, "arm_can_pick_up": true or false, "smallest_cm": [low, high], "middle_cm": [low, high], "largest_cm": [low, high]}}]}}
with one entry per name, in the same order.
- "single_solid_object": a typical one is one solid thing that keeps its shape. False for a liquid, a powder, a pile or set of many, a living animal or person, a piece of clothing or cloth, a material, a dish of loose food, a place, a building, a vehicle, a part fixed in place, or a word that mostly means something else.
- "arm_can_pick_up": a small robot arm with a two-finger gripper that opens 7.5 cm could pick one up from a table.
- The three sizes are the extents of the box that encloses a typical one, sorted smallest to largest, each as a low-to-high range in centimetres. These are your best guesses.

{names}"""


def lvis(path):
    for definition1, definition2, name in re.findall(r"'def': (?:'((?:[^'\\]|\\.)*)'|\"([^\"]*)\"), 'name': '([^']*)'", Path(path).read_text()):
        yield re.sub(r"_\(.*\)$", "", name).replace("_", " ").lower(), definition1 or definition2


def things(path):
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            yield row["Word"].lower(), row["Definition (from WordNet, Google, or Wikipedia)"]


def open_images(path):
    with open(path, newline="") as f:
        for _, label in csv.reader(f):
            yield label.lower(), ""


def read_wordnet(path):
    """({synset id: (words, gloss, hyponym ids)}, {lemma: set of synset ids}) from WordNet's data.noun."""
    synsets, lemmas = {}, collections.defaultdict(set)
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
        for word in words:
            lemmas[word.replace("_", " ").lower()].add(parts[0])
    return synsets, lemmas


def wordnet(synsets):
    """First lemma and gloss of every noun synset under artifact.n.01, food.n.01 and food.n.02."""
    roots = [k for k, (words, gloss, _) in synsets.items() if words[0] in ("artifact", "food") and (gloss.startswith("a man-made object") or gloss.startswith("any substance that can be metabolized") or gloss.startswith("any solid substance"))]
    queue, done = list(roots), set(roots)
    while queue:
        words, gloss, children = synsets[queue.pop(0)]
        yield words[0].replace("_", " ").lower(), gloss
        for child in children:
            if child not in done:
                done.add(child)
                queue.append(child)


def split_held_out():
    return set(json.loads((DATA / "split_v0.json").read_text())["held_out_objects"]) | set(json.loads((DATA / "names_v3_split.json").read_text())["held_out"])


def eval_object_names():
    """Every object name of dev, dev2 and test (names only)."""
    names = set()
    for file in ("dev_v0.jsonl", "dev2_v0.jsonl", "test_v0.jsonl"):
        names |= {json.loads(line)["object_name"] for line in (DATA / file).read_text().splitlines() if line.strip()}
    return names


def shares(name, phrase, others, lemmas):
    """Why a name is too close to one of `others` (a head word or a WordNet synset in common), or None."""
    words = set(phrase.replace("-", " ").split()) | {name}
    for other in sorted(others):
        if any(w in (other, other + "s", other + "es") for w in words):
            return f"shares a head word with {other!r}"
        if len(other) >= 3 and any(w != other and w.endswith((other, other + "s", other + "es")) for w in (name, phrase.split()[-1])):
            return f"ends in {other!r}"
        if (lemmas.get(phrase, set()) | lemmas.get(name, set())) & lemmas.get(other, set()):
            return f"shares a WordNet synset with {other!r}"
    return None


def cached_calls(cache_file, jobs, prompt_of, parse_answer, max_tokens=6000):
    """{job key: parsed answer} for every job, asking only those not in the JSONL cache."""
    done = {}
    if cache_file.exists():
        for line in cache_file.read_text().splitlines():
            row = json.loads(line)
            done[row["key"]] = row["answer"]
    lock = threading.Lock()

    def one(job):
        key, payload = job
        try:
            text, _ = chat(MODEL, prompt_of(payload), BUDGET, CAP, max_tokens=max_tokens)
            answer = parse_answer(json.loads(text))
        except OverCap as error:
            print("cap:", error)
            return
        except (RuntimeError, ValueError, KeyError, TypeError) as error:
            print("failed:", key, str(error)[:160])
            return
        with lock:
            done[key] = answer
            with cache_file.open("a") as f:
                f.write(json.dumps(dict(key=key, answer=answer)) + "\n")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, [job for job in jobs if job[0] not in done]))
    return done


def judge_names(cache_file, candidates, prompt):
    """{phrase: the teacher's entry for it}, asked in batches of names that have no saved answer yet. The cache is
    one JSON line per batch ({"key", "answer": {phrase: entry}}); a phrase answered in any earlier batch is reused."""
    known = {}
    if cache_file.exists():
        for line in cache_file.read_text().splitlines():
            known.update({k: v for k, v in json.loads(line)["answer"].items() if isinstance(v, dict)})
    todo = [c for c in candidates if c["phrase"] not in known]
    batches = [todo[k: k + BATCH] for k in range(0, len(todo), BATCH)]
    fresh = cached_calls(cache_file, [("|".join(c["phrase"] for c in batch), batch) for batch in batches],
                         lambda batch: prompt.format(names="\n".join(f"- {c['phrase']}: {c['definition']}" for c in batch)),
                         lambda answer: {str(i["name"]).lower().strip(): i for i in answer["items"]})
    for batch in batches:
        known.update({k: v for k, v in (fresh.get("|".join(c["phrase"] for c in batch)) or {}).items() if isinstance(v, dict)})
    return known


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("lists", "cache", "out"):
        ap.add_argument(f"--{name}", required=True)
    args = ap.parse_args()
    lists, cache = Path(args.lists).expanduser(), Path(args.cache).expanduser()
    synsets, lemmas = read_wordnet(lists / "wn31" / "dict" / "data.noun")
    rooms = [r.strip() for r in ROOMS.replace("\n", " ").split(";") if r.strip()]
    written = cached_calls(cache / "room_lists.jsonl", [(room, room) for room in rooms], lambda room: LIST_PROMPT.format(room=room),
                           lambda answer: [dict(name=str(i["name"]).lower().strip(), definition=str(i.get("definition", ""))) for i in answer["items"]], max_tokens=12000)
    feeds = dict(lvis=lvis(lists / "lvis_v1_categories.txt"), things=things(lists / "things_concepts.tsv"), open_images=open_images(lists / "class-descriptions-boxable.csv"), wordnet=wordnet(synsets),
                 teacher_lists=[(item["name"], item["definition"]) for room in rooms for item in written.get(room, [])])
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"]) | set(json.loads((DATA / "sizes_auto_v5.json").read_text())["objects"])
    referenced = set(json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["objects"]) | trained
    # held-out: the unseen-object names of dev, dev2 and test, the split's held-out lists, and every other eval object name that has no training row
    blocked = held_out_names() | split_held_out() | (eval_object_names() - trained)
    raw, dropped, raw_by_source = collections.defaultdict(list), collections.Counter(), collections.Counter()
    for source in SOURCES:
        for phrase, definition in feeds[source]:
            phrase = re.sub(r"\s+", " ", phrase).strip()
            raw_by_source[source] += 1
            if not WORD.match(phrase) or len(phrase.split()) > 3:
                dropped["not a plain phrase of one to three words"] += 1
                continue
            name = P.head_noun(phrase)
            if phrase in referenced:
                reason = "has a size reference already (a training name)"
            elif name in blocked:
                reason = "a held-out name: an unseen-object name of dev, dev2 or test, a name of the split's held-out lists, or an eval object name with no training row"
            elif name in P.VAGUE | P.DEFORMABLE | P.FIXTURE | P.NOT_A_THING | P.TABLE | set(P.EXCLUDED_OBJECTS) or P.is_plural(name) or name in NOT_ONE_THING or len(name) < 3:
                reason = "outside scope v0 or not one nameable thing"
            elif set(phrase.split()) & P.BAD_WORDS or not P.parse(f"put the {phrase} in the bowl").ok or P.parse(f"put the {phrase} in the bowl").object != name:
                reason = "the task parser cannot read the phrase"
            else:
                close = shares(name, phrase, blocked, lemmas)
                reason = f"too close to a held-out name: {close.split(' with ')[0].split(' in ')[0]}" if close else None
            if reason:
                dropped[reason] += 1
                continue
            raw[name].append(dict(name=name, head=name, phrase=phrase, source=source, definition=definition or (synsets[sorted(lemmas[phrase])[0]][1] if phrase in lemmas else "")))
    frozen = DATA / "fresh_v0_names.json"          # the fresh set's draw is made once and kept
    frozen_phrases = json.loads(frozen.read_text())["phrases"] if frozen.exists() else {}
    candidates = []
    for name, entries in raw.items():
        one_word = [e for e in entries if e["phrase"] == name]
        if name in frozen_phrases:          # a frozen held-out name keeps the entry it was drawn with
            candidates.append(dict(next(e for e in entries if e["phrase"] == frozen_phrases[name]), keyed_by="head noun"))
            continue
        if name in referenced and name not in trained:
            dropped["head noun has a reviewed range but no training row"] += len(entries)
            continue
        if name in trained:          # the head noun is a training name: each longer phrase is its own name
            by_phrase = entries
        elif one_word:
            candidates.append(dict(one_word[0], keyed_by="head noun"))
            continue
        elif len({e["phrase"] for e in entries}) == 1:
            candidates.append(dict(entries[0], keyed_by="head noun"))
            continue
        else:
            by_phrase = entries
        seen = set()
        for e in by_phrase:
            if e["phrase"] not in seen and e["phrase"] != name:
                seen.add(e["phrase"])
                candidates.append(dict(e, name=e["phrase"], keyed_by="phrase"))
    random.Random(SEED).shuffle(candidates)
    judged = judge_names(cache / "filter.jsonl", candidates, FILTER_PROMPT)
    span = lambda v: isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) and x > 0 for x in v)      # noqa: E731
    kept, not_kept = [], collections.Counter()
    for batch in [candidates]:
        for c in batch:
            guess = judged.get(c["phrase"])
            if not guess or not all(span(guess.get(k)) for k in ("smallest_cm", "middle_cm", "largest_cm")):
                not_kept["no readable answer"] += 1
            elif guess.get("single_solid_object") is not True:
                not_kept["not one solid thing"] += 1
            elif guess.get("arm_can_pick_up") is not True:
                not_kept["the arm cannot pick it up"] += 1
            elif guess["smallest_cm"][1] < 0.5 or sum(guess["largest_cm"]) / 2 > 30:
                not_kept["outside 5 mm to 30 cm"] += 1
            elif sum(guess["middle_cm"]) / 2 / 100 > GRIPPER_MAX_WIDTH_M:
                not_kept["middle extent over 7.5 cm"] += 1
            else:
                kept.append(dict(c, guess_cm=[guess["smallest_cm"], guess["middle_cm"], guess["largest_cm"]]))
    kept.sort(key=lambda c: c["name"])
    sensed = judge_names(cache / "sense.jsonl", kept, SENSE)
    passed_filter = len(kept)
    kept = [c for c in kept if (sensed.get(c["phrase"]) or {}).get("one_hand_object") is True]
    not_kept["sense question: not a one-hand object (or no answer)"] = passed_filter - len(kept)
    if frozen.exists():
        held = json.loads(frozen.read_text())["names"]
        assert set(held) <= {c["name"] for c in kept}, sorted(set(held) - {c["name"] for c in kept})
    else:
        held = sorted(random.Random(SEED).sample([c["name"] for c in kept if c["keyed_by"] == "head noun"], HOLD_OUT))
        frozen.write_text(json.dumps(dict(note="The 40 names held out of the broad name set for the fresh eval set, drawn once with a fixed seed from the kept names keyed by head noun. No label and no training row.", seed=SEED, names=held, phrases={c["name"]: c["phrase"] for c in kept if c["name"] in held}), indent=1) + "\n")
    near_held = {}
    for c in kept:
        if c["name"] not in held:
            why = shares(c["name"], c["phrase"], set(held), lemmas)
            if why:
                near_held[c["name"]] = why
    for c in kept:
        c["role"] = "fresh_held_out" if c["name"] in held else "near_fresh_held_out" if c["name"] in near_held else "train"
    count = lambda rows: dict(collections.Counter(c["source"] for c in rows))      # noqa: E731
    out = dict(name="broad_v10_names", rule="scenespec/tasks/build_name_pool_v10.py", filter_model=f"openai: {MODEL}", seed=SEED,
               counts=dict(raw_by_source=dict(raw_by_source), dropped_before_the_filter=dict(dropped.most_common()), candidates=len(candidates), candidates_by_source=count(candidates),
                           not_kept_by_the_filter=dict(not_kept.most_common()), kept=len(kept), kept_by_source=count(kept), kept_by_key=dict(collections.Counter(c["keyed_by"] for c in kept)),
                           fresh_held_out=len(held), near_fresh_held_out=len(near_held),
                           for_training=sum(c["role"] == "train" for c in kept), for_training_by_source=count([c for c in kept if c["role"] == "train"])),
               fresh_held_out=held, near_fresh_held_out=near_held, names=kept)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"], indent=1))
    print("held out:", held)


if __name__ == "__main__":
    main()
