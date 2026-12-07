"""Overlap of the multi-object test items with the multi-object training rows. Sentences and names only; no score.

Sentences are normalised: lower case, punctuation removed, whitespace collapsed. Counted over the test items:
  exact            the sentence equals a training sentence
  near             not exact, and the word-set Jaccard similarity with some training sentence is 0.8 or more
  names_swapped    not exact, and the sentence equals a training sentence once every object name is replaced by a
                   placeholder (the target phrase is kept)
  template_shared  the template (object names AND the target phrase replaced by placeholders) is the template of
                   some training row
  name sets        items whose set of object names equals a training row's set; items whose set of task object names
                   equals a training row's; items with a pair of names that some training row also holds together

    python -m scenespec.multi.contamination --test scenespec/multi/data/test_multi_v1.jsonl --out scenespec/results/multi_v1_contamination.json
"""
import argparse
import itertools
import json
import re
from pathlib import Path

OUT = Path(__file__).parent / "data"
NEAR = 0.8


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' -]", " ", text.lower())).strip()


def masked(row, target=True):
    """The sentence with each object name (longest first) replaced by OBJ, and the target phrase by TGT when asked."""
    text = norm(row["text"])
    for name in sorted(row["contract"]["objects"], key=len, reverse=True):
        text = re.sub(rf"(?<![a-z0-9]){re.escape(norm(name))}(?![a-z0-9])", "OBJ", text)
    text = re.sub(r"\b(a|an) OBJ\b", "a OBJ", text)
    if target:
        text = re.sub(rf"(?<![a-z0-9]){re.escape(norm(row['contract']['target']))}$", "TGT", text)
    return text


def template(row):
    return masked(row, target=True)


def report(test, train):
    sentences = {norm(r["text"]) for r in train}
    words = [frozenset(s.split()) for s in sentences]
    swapped, templates = {masked(r, target=False) for r in train}, {template(r) for r in train}
    sets, tasks = {frozenset(r["contract"]["objects"]) for r in train}, {frozenset(r["contract"]["task"]) for r in train}
    pairs = {frozenset(p) for r in train for p in itertools.combinations(r["contract"]["objects"], 2)}
    out = dict(items=len(test), exact=0, near=0, names_swapped=0, template_shared=0, same_object_name_set=0, same_task_name_set=0, shares_a_name_pair=0)
    for t in test:
        s = norm(t["text"])
        if s in sentences:
            out["exact"] += 1
        else:
            mine = frozenset(s.split())
            out["near"] += any(len(mine & w) / len(mine | w) >= NEAR for w in words)
            out["names_swapped"] += masked(t, target=False) in swapped
        out["template_shared"] += template(t) in templates
        out["same_object_name_set"] += frozenset(t["contract"]["objects"]) in sets
        out["same_task_name_set"] += frozenset(t["contract"]["task"]) in tasks
        out["shares_a_name_pair"] += any(frozenset(p) in pairs for p in itertools.combinations(t["contract"]["objects"], 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="append", required=True, help="label=path, or a path")
    ap.add_argument("--train", default=str(OUT / "sft_multi_v1_verified.jsonl"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    read = lambda p: [json.loads(line) for line in Path(p).read_text().splitlines() if line.strip()]      # noqa: E731
    train = read(args.train)
    result = dict(note="Sentences and names only; no model answer and no score.", near_duplicate=f"not exact, and word-set Jaccard {NEAR} or more with a training sentence",
                  template="the sentence in lower case with every object name and the target phrase replaced by placeholders",
                  training=dict(rows=len(train), distinct_sentences=len({norm(r["text"]) for r in train}), distinct_templates=len({template(r) for r in train}),
                                distinct_templates_by_kind={k: len({template(r) for r in train if r["kind"] == k}) for k in ("clutter", "two")}), sets={})
    for entry in args.test:
        label, _, path = entry.rpartition("=")
        test = read(path)
        result["sets"][label or path] = dict(all=report(test, train), **{k: report([t for t in test if t["kind"] == k], train) for k in ("clutter", "two")}, distinct_templates=len({template(t) for t in test}))
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
