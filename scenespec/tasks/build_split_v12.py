"""Name split for the size skill experiment v12 (DECISIONS.md, 2026-12-06 night), made before any v12 row is built.

Held-out part: every table name the generator's default unseen bucket can draw, every table name that shares a head
word or a WordNet synset with one of them (the `shares` rule of build_name_pool_v10.py), and a random 15 percent of
all other table names (seed 20261206). Held-out names never appear in a training row, and the generator's unseen
bucket draws only held-out names. Training part: all other table names. The v3u training names are already in the
v11 rows and stay in the training part.

    python -m scenespec.tasks.build_split_v12        (reads WordNet from the external lists folder; no model, no network)
"""
import json
import random
from pathlib import Path

from scenespec.make_items import TABLE, TRAIN_NAMES, pools
from scenespec.size_lookup import load_chain
from scenespec.tasks import build_name_pool_v10 as V10
from scenespec.tasks.parse import head_noun

DATA = Path(__file__).parents[1] / "data"
LISTS = Path.home() / "Documents" / "Halo-Competition" / "external_lists"
SEED, SHARE = 20261206, 0.15


def main():
    table = json.loads(TABLE.read_text())["names"]
    trained = set(json.loads(TRAIN_NAMES.read_text())["names"])
    objects, targets = load_chain()
    pool, _ = pools(objects, targets, split=None)          # the default unseen bucket before any split
    _, lemmas = V10.read_wordnet(LISTS / "wn31" / "dict" / "data.noun")
    drawn = set(pool)
    others = sorted(n for n in table if n not in trained and n not in drawn)
    close = {n for n in others if V10.shares(head_noun(n), n, drawn, lemmas)}
    rest = sorted(set(others) - close)
    sampled = set(random.Random(SEED).sample(rest, round(SHARE * len(rest))))
    held = drawn | close | sampled
    train = sorted(n for n in table if n not in held)
    assert not held & trained
    out = dict(name="names_v12_split", rule="scenespec/tasks/build_split_v12.py; DECISIONS.md 2026-12-06 night", seed=SEED,
               counts=dict(table=len(table), v3u_training_names=len(trained), held_out=len(held), held_out_drawn_by_the_default_unseen_bucket=len(drawn), held_out_shares_a_head_word_or_synset=len(close),
                           held_out_random_15_percent=len(sampled), training_part=len(train), training_part_new_names=len(train) - len(trained)),
               held_out=sorted(held), training=train)
    (DATA / "names_v12_split.json").write_text(json.dumps(out) + "\n")
    print(json.dumps(out["counts"], indent=1))


if __name__ == "__main__":
    main()
