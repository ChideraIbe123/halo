"""Build the ranked pool of NEW training object names by a fixed rule (project_logs/DECISIONS.md, 2026-12-02,
"Rule for new training names"). Nothing is hand-picked here; the participant reviews the output.

Sources, in order: (1) object names of in-scope train-bucket labels that have no size reference, by label count;
(2) object names from every other DROID task string, found by a rough parse, by episode count, kept only when the
name is an LVIS category word; (3) only while the pool is short of POOL_SIZE: YCB object names in list order, then LVIS "frequent" categories in id order.

    python -m scenespec.tasks.build_name_pool --droid_meta <droid>/meta/episodes --lvis <lvis_v1_categories.py> --ycb <objects.json> --out scenespec/data/name_pool_v3.json
"""
import argparse
import collections
import glob
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from scenespec.tasks import parse as P

DATA = Path(__file__).parents[1] / "data"
MIN_EPISODES = 2          # a name from the rough parse must be this common
POOL_SIZE = 150           # the lists are used only while DROID's own names are fewer than this
# Words a label uses as an object that are not one nameable thing: shapes, categories, materials, and parse debris.
NOT_ONE_THING = frozenset("""cylinder square circle triangle rectangle sphere disk disc cube shape block figure
fruit vegetable tool utensil cutlery snack drink food toy gadget substance vessel garbage trash liquid water sauce salt
metal foam plastic wood wooden glass paper rubber purple yellow green blue red orange white black pink brown grey gray silver
pack package cover head core blob slice maker holder driver other another item lying neatly horizontally vertically
markup pee sick id clothe botte bock satchet sacket satchel door cart console racket umbrella broom iron wagon
robot gripper hand arm object objects thing things stuff piece pieces part parts side end top bottom lid""".split())
ROUGH = re.compile(r"\b(?:put|place|pick up|pick|take|move|get|grab|lift|remove|push|pull|slide|drop|insert|turn|flip|stack|close|open|shake|pour|use|hold|hang|press)"
                   r" (?:up )?(?:the|a|an|one) ([a-z' -]+?)(?= (?:from|in|into|on|onto|to|off|out|and|then|up|inside|towards|toward|with|at|near|next|forward|backward|backwards|left|right|"
                   r"upright|upside|over|down|away|across|around|by|so|until|slightly|clockwise|anticlockwise|aside|closer|further|back|together|between|under|behind|beside)\b|[,.]|$)")


APPEARANCE = frozenset("""red orange yellow green blue purple pink brown black white grey gray silver gold golden clear transparent dark light bright small big large
little tiny long short first second other left right top bottom same plastic wooden metal metallic steel glass rubber paper toy stuffed""".split())


def search_phrase(name, phrases):
    """What to search the web for: the name's most common DROID phrase with words of colour, size and material
    removed, so "mouse" is searched as "computer mouse" when that is how the labels say it."""
    cleaned = collections.Counter()
    for phrase, count in phrases.items():
        words = [w for w in phrase.split() if w not in APPEARANCE][-3:]
        while words and words[0] in ("of", "the", "through", "a", "an", "to", "and"):          # debris of the rough parse
            words = words[1:]
        if words and P.head_noun(" ".join(words)) == name:
            cleaned[" ".join(words[-3:])] += count
    return cleaned.most_common(1)[0][0] if cleaned else name


def lvis_words(path):
    """Single words that name an LVIS category: a one-word synonym, or the last word of a longer one. The file is
    read as text, never run."""
    words = set()
    for group in re.findall(r"'synonyms': \[([^\]]*)\]", Path(path).read_text()):
        for synonym in re.findall(r"'([^']+)'", group):
            words.add(re.sub(r"_\(.*\)$", "", synonym).split("_")[-1].lower())
    return words


def list_names(lvis_path, ycb_path):
    """[(name, source)]: YCB object names in list order (the last word of each), then LVIS frequent categories in id
    order (the first one-word synonym)."""
    out = [(re.sub(r"^\d+[-_a-z]*?_", "", entry).split("_")[-1].lower(), "ycb_list") for entry in json.loads(Path(ycb_path).read_text())["objects"]]
    for frequency, synonyms in re.findall(r"'frequency': '(\w)'.*?'synonyms': \[([^\]]*)\]", Path(lvis_path).read_text()):
        single = [w for w in re.findall(r"'([^']+)'", synonyms) if "_" not in w]
        if frequency == "f" and single:
            out.append((single[0].lower(), "lvis_frequent"))
    return out


def blocked_names():
    """Object names that must never be trained on as new names: every object name of the dev and test sets and every
    held-out object name of the split."""
    names = set(json.loads((DATA / "split_v0.json").read_text())["held_out_objects"])
    for file in ("dev_v0.jsonl", "test_v0.jsonl"):
        names |= {json.loads(line)["object_name"] for line in (DATA / file).read_text().splitlines() if line.strip()}      # inputs only
    return names


def why_dropped(name, blocked, referenced):
    """The first reason the fixed rule drops a name, or None."""
    if name in referenced:
        return "has a size reference already"
    if name in blocked:
        return "dev, test or held-out object name"
    for other in blocked:
        if len(other) >= 3 and name != other and name.endswith((other, other + "s", other + "es")):          # "sunglasses" ends with the plural of "glass"
            return f"plural or compound of the dev/test name {other!r}"
    if name in P.VAGUE | P.DEFORMABLE | P.FIXTURE | P.NOT_A_THING | P.TABLE | set(P.EXCLUDED_OBJECTS) or P.is_plural(name):
        return "outside scope v0 (vague, deformable, fixture, not a thing, or plural)"
    if name in NOT_ONE_THING or len(name) < 3:
        return "not one nameable thing"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--droid_meta", required=True)
    ap.add_argument("--lvis", required=True)
    ap.add_argument("--ycb", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    referenced = set(json.loads((DATA / "sizes_v3_reviewed.json").read_text())["objects"])
    blocked, lvis = blocked_names(), lvis_words(args.lvis)
    scoped = [json.loads(line) for line in (DATA / "droid_tasks_v0.jsonl").read_text().splitlines() if line.strip()]
    train, phrases = collections.defaultdict(list), collections.defaultdict(collections.Counter)
    for row in scoped:
        if row["bucket"] == "train" and P.parse(row["text"]).ok:
            train[row["object"]].append(row["text"])
            phrases[row["object"]][row["object_phrase"]] += 1
    scoped_texts = {row["text"] for row in scoped}
    rough, examples = collections.Counter(), {}
    for file in sorted(glob.glob(str(Path(args.droid_meta) / "*" / "*.parquet"))):
        for row in pq.read_table(file, columns=["tasks"]).to_pylist():
            for text in row["tasks"] or []:
                text = P.normalize(text)
                if not text or text in scoped_texts:
                    continue
                for phrase in ROUGH.findall(text):
                    name = P.head_noun(phrase.strip())
                    rough[name] += 1
                    phrases[name][phrase.strip()] += 1
                    examples.setdefault(name, text)
    pool, dropped = [], collections.Counter()
    for name, texts in sorted(train.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        reason = why_dropped(name, blocked, referenced)
        if reason:
            dropped[f"train labels: {reason}"] += 1
            continue
        pool.append(dict(name=name, source="train_labels", real_sentences=len(texts), other_droid_episodes=rough.get(name, 0), in_lvis=name in lvis, example=texts[0], search_phrase=search_phrase(name, phrases[name])))
    taken = {p["name"] for p in pool}
    for name, count in rough.most_common():
        if count < MIN_EPISODES:
            break
        if name in taken or name in train:
            continue
        reason = why_dropped(name, blocked, referenced) or (None if name in lvis else "rough parse: not an LVIS category word")
        if reason:
            dropped[f"other DROID strings: {reason}"] += 1
            continue
        pool.append(dict(name=name, source="other_droid_strings", real_sentences=0, other_droid_episodes=count, in_lvis=True, example=examples[name], search_phrase=search_phrase(name, phrases[name])))
    for name, source in list_names(args.lvis, args.ycb):
        if len(pool) >= POOL_SIZE:
            break
        if name in {p["name"] for p in pool} or name in train:
            continue
        reason = why_dropped(name, blocked, referenced)
        if reason:
            dropped[f"{source}: {reason}"] += 1
            continue
        pool.append(dict(name=name, source=source, real_sentences=0, other_droid_episodes=rough.get(name, 0), in_lvis=name in lvis, example="", search_phrase=name))
    out = dict(name="name_pool_v3", rule="project_logs/DECISIONS.md, 2026-12-02, Rule for new training names", min_episodes=MIN_EPISODES,
               counts=dict(pool=len(pool), from_train_labels=sum(p["source"] == "train_labels" for p in pool), from_other_droid_strings=sum(p["source"] == "other_droid_strings" for p in pool),
                           from_ycb_list=sum(p["source"] == "ycb_list" for p in pool), from_lvis_frequent=sum(p["source"] == "lvis_frequent" for p in pool)),
               dropped=dict(dropped), names=pool)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"]))
    print([p["search_phrase"] for p in pool])


if __name__ == "__main__":
    main()
