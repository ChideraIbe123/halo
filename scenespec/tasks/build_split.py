"""Build the task table and the train / eval split from DROID's task labels.

Reads the `tasks` column of DROID's episode metadata, keeps the labels scope v0 covers (scenespec.tasks.parse),
measures how many object names the rl-gym noun table covers, and holds out whole object names and object+target
pairs so they never appear in training.

    python -m scenespec.tasks.build_split --droid_meta <droid>/meta/episodes --labelled_episodes scenespec/data/labelled_episodes.txt --out scenespec/data
"""
import argparse
import collections
import glob
import hashlib
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from scenespec.tasks.parse import normalize, parse

SPLIT_NAME = "split_v0"
# Keys of rl-gym's SHAPES table (src/rlgym/sim_replay.py), which matches them as substrings of the noun.
SHAPE_KEYS = ("block", "cube", "marker", "pen", "toy", "plate", "bottle", "container", "cup", "can")
PROTECTED_TARGETS = 15      # the most common targets stay in training: holding one out removes every task that uses it
HELD_OUT_OBJECT_SHARE = 0.2
HELD_OUT_PAIR_SHARE = 0.1
MIN_PAIR_TEXTS = 3
EVAL_SEEN_SHARE = 0.08
TIERS = ((50, "head"), (10, "mid"), (0, "tail"))


def rank(key):
    """A fixed pseudo-random order: the same key always sorts to the same place."""
    return hashlib.sha256(f"{SPLIT_NAME}:{key}".encode()).hexdigest()


def read_labels(droid_meta, labelled):
    """{normalized text: [episode count, appears in a labelled episode]} over every non-empty task string."""
    labels = collections.defaultdict(lambda: [0, False])
    files = sorted(glob.glob(str(Path(droid_meta) / "*" / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files under {droid_meta}")
    for file in files:
        for row in pq.read_table(file, columns=["episode_index", "tasks"]).to_pylist():
            for text in row["tasks"] or []:
                text = normalize(text)
                if text:
                    labels[text][0] += 1
                    labels[text][1] |= row["episode_index"] in labelled
    return labels


def covered_as_implemented(phrase):
    return any(key in phrase for key in SHAPE_KEYS)


def tier(count):
    return next(name for floor, name in TIERS if count >= floor)


def choose_held_out_objects(object_texts, target_texts):
    protected = {t for t, _ in target_texts.most_common(PROTECTED_TARGETS)}
    strata = collections.defaultdict(list)
    for noun, count in object_texts.items():
        if noun not in protected:
            strata[(tier(count), noun in SHAPE_KEYS)].append(noun)
    held = set()
    for nouns in strata.values():
        held.update(sorted(nouns, key=rank)[: math.ceil(HELD_OUT_OBJECT_SHARE * len(nouns))])
    return held, protected


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--droid_meta", required=True, help="DROID meta/episodes folder (LeRobot v3 layout)")
    ap.add_argument("--labelled_episodes", required=True, help="text file of episode ids kept out of training")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    labelled = {int(x) for x in Path(args.labelled_episodes).read_text().replace(",", " ").split()}
    labels = read_labels(args.droid_meta, labelled)
    parsed = {text: parse(text) for text in labels}
    reasons = collections.Counter(p.reason or "in_scope" for p in parsed.values())
    tasks = {text: p for text, p in parsed.items() if p.ok}

    object_texts = collections.Counter(p.object for p in tasks.values())
    target_texts = collections.Counter(p.target for p in tasks.values())
    object_episodes = collections.Counter()
    for text, p in tasks.items():
        object_episodes[p.object] += labels[text][0]

    held_objects, protected = choose_held_out_objects(object_texts, target_texts)
    words = {text: set(text.replace(",", " ").split()) for text in tasks}
    mentions_held = {text for text in tasks if words[text] & held_objects}

    # pairs are chosen among what would otherwise train
    pool = {text: p for text, p in tasks.items() if text not in mentions_held}
    pair_texts = collections.Counter((p.object, p.target) for p in pool.values())
    candidates = sorted((pair for pair, n in pair_texts.items() if n >= MIN_PAIR_TEXTS), key=rank)
    held_pairs = set()
    for pair in candidates[: math.ceil(HELD_OUT_PAIR_SHARE * len(candidates))]:
        rest = [q for q in pair_texts if q != pair and q not in held_pairs]
        if any(q[0] == pair[0] for q in rest) and any(q[1] == pair[1] for q in rest):
            held_pairs.add(pair)

    # one group = one (object phrase, relation, target phrase): rewordings of the same task share a bucket
    group_of = {text: (p.object_phrase, p.relation, p.target_phrase) for text, p in tasks.items()}
    labelled_groups = {group_of[text] for text in tasks if labels[text][1]}
    bucket = {}
    for text, p in tasks.items():
        if p.object in held_objects:
            bucket[text] = "eval_unseen_object"
        elif p.target in held_objects:
            bucket[text] = "eval_unseen_target"
        elif text in mentions_held:
            bucket[text] = "excluded_mentions_held_out"
        elif (p.object, p.target) in held_pairs:
            bucket[text] = "eval_unseen_pair"
        elif group_of[text] in labelled_groups or int(rank(group_of[text])[:8], 16) / 16**8 < EVAL_SEEN_SHARE:
            bucket[text] = "eval_seen"
        else:
            bucket[text] = "train"

    train = [text for text, b in bucket.items() if b == "train"]
    train_objects = {tasks[t].object for t in train}
    train_targets = {tasks[t].target for t in train}
    train_pairs = {(tasks[t].object, tasks[t].target) for t in train}
    train_groups = {group_of[t] for t in train}
    train_words = set().union(*(words[t] for t in train))
    checks = {
        "held_out_object_word_in_train": sorted(train_words & held_objects),
        "held_out_pair_in_train": sorted(map(list, train_pairs & held_pairs)),
        "unseen_pair_object_missing_from_train": sorted({o for o, _ in held_pairs} - train_objects),
        "unseen_pair_target_missing_from_train": sorted({g for _, g in held_pairs} - train_targets),
        "eval_group_in_train": sum(group_of[t] in train_groups for t, b in bucket.items() if b.startswith("eval_")),
        "labelled_episode_text_in_train": sum(labels[t][1] for t in train),
        "eval_seen_object_missing_from_train": sorted({tasks[t].object for t, b in bucket.items() if b == "eval_seen"} - train_objects),
    }
    failed = {k: v for k, v in checks.items() if v and k != "eval_seen_object_missing_from_train"}
    if failed:
        raise SystemExit(f"split is not clean: {failed}")

    strict = {n for n in object_texts if n in SHAPE_KEYS}
    loose_texts = sum(covered_as_implemented(p.object_phrase) for p in tasks.values())
    uncovered = [(n, c) for n, c in object_texts.most_common() if n not in strict]
    coverage = {
        "shape_keys": list(SHAPE_KEYS),
        "distinct_object_names": len(object_texts),
        "names_covered_exact": len(strict),
        "names_uncovered_exact": len(object_texts) - len(strict),
        "texts": len(tasks),
        "texts_covered_exact": sum(object_texts[n] for n in strict),
        "texts_covered_substring_as_implemented": loose_texts,
        "episodes": sum(object_episodes.values()),
        "episodes_covered_exact": sum(object_episodes[n] for n in strict),
        "top_uncovered_by_texts": uncovered[:40],
        "covered_counts": {n: object_texts[n] for n in sorted(strict, key=lambda n: -object_texts[n])},
    }
    summary = {
        "name": SPLIT_NAME,
        "source": "DROID episode metadata, `tasks` column",
        "labels_distinct": len(labels),
        "labels_episodes": sum(v[0] for v in labels.values()),
        "scope_filter": dict(reasons.most_common()),
        "settings": dict(protected_targets=PROTECTED_TARGETS, held_out_object_share=HELD_OUT_OBJECT_SHARE, held_out_pair_share=HELD_OUT_PAIR_SHARE,
                         min_pair_texts=MIN_PAIR_TEXTS, eval_seen_share=EVAL_SEEN_SHARE, tiers=[list(t) for t in TIERS]),
        "protected_targets": sorted(protected),
        "held_out_objects": {n: object_texts[n] for n in sorted(held_objects, key=lambda n: -object_texts[n])},
        "held_out_pairs": sorted(map(list, held_pairs)),
        "buckets_texts": dict(collections.Counter(bucket.values()).most_common()),
        "buckets_groups": dict(collections.Counter(b for _, b in {(group_of[t], b) for t, b in bucket.items()}).most_common()),
        "buckets_distinct_objects": {b: len({tasks[t].object for t, x in bucket.items() if x == b}) for b in sorted(set(bucket.values()))},
        "labelled_episode_texts_in_scope": sum(labels[t][1] for t in tasks),
        "checks": checks,
        "coverage": coverage,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "droid_tasks_v0.jsonl", "w") as f:
        for text in sorted(tasks):
            p = tasks[text]
            f.write(json.dumps(dict(text=text, object=p.object, object_phrase=p.object_phrase, target=p.target, target_phrase=p.target_phrase, relation=p.relation,
                                    form=p.form, episodes=labels[text][0], labelled=labels[text][1], bucket=bucket[text])) + "\n")
    with open(out / "unsupported_v0.jsonl", "w") as f:
        for text in sorted(parsed):
            p = parsed[text]
            if not p.ok and p.form:      # read as pick and place, but outside what scope v0 can express
                f.write(json.dumps(dict(text=text, reason=p.reason, object=p.object_phrase, target=p.target_phrase, relation=p.relation, source=p.source, episodes=labels[text][0])) + "\n")
    (out / f"{SPLIT_NAME}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("scope_filter", "buckets_texts", "buckets_groups", "buckets_distinct_objects", "held_out_objects", "held_out_pairs", "checks", "coverage")}, indent=1))


if __name__ == "__main__":
    main()
