"""Our own contamination report: task sentences and object names of every eval set against the training set.
No model, no scoring; only the sentences and names of the sets are read (the sealed sets included).

Sentences are normalised: lower case, punctuation removed, whitespace collapsed. Counted per set:
  exact          the sentence equals a training sentence
  near           not exact, and the word-set Jaccard similarity with some training sentence is 0.8 or more
                 (the definition of near duplicate; NEAR below)
  object_swapped not exact, and the sentence equals a training sentence once each side's own object phrase
                 (the contract's object) is replaced by one placeholder
  both_swapped   as above with the target phrase replaced too (information only)
  names          object names shared with training, by the eval command's own test (`--vote_names`,
                 train_names_v12.json: `task["object_name"] in names`)
The training sentences are the `Task: "..."` lines of the scene rows; replay rows and size rows (prompts with no scene
task) hold no task sentence and are only counted.

    PYTHONPATH=. python -m scenespec.analysis.contamination --out scenespec/results/contamination_v2.json [--extra "generated 1,000=<tasks.jsonl>"] [--notes <table.md>]
"""
import argparse
import collections
import json
import re
from pathlib import Path

DATA = Path(__file__).parent.parent / "data"
NEAR = 0.8
SETS = (("dev", "dev_v0.jsonl"), ("dev2", "dev2_v0.jsonl"), ("test", "test_v0.jsonl"), ("fresh", "fresh_v0.jsonl"), ("set A", "heldout_v2_set_a.jsonl"), ("set B", "heldout_v2_set_b.jsonl"))
BY_BUCKET = {"test"}
SCENE = re.compile(r'Task: "(.*?)"\nObject to move: (.*?)\nTarget: (.*?)\n', re.S)
COLUMNS = ("tasks", "distinct_sentences", "exact", "near", "object_swapped", "both_swapped", "object_names", "object_names_in_training", "tasks_with_training_name")


def norm(text):
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def mask(text, *phrases):
    """The normalised sentence with each phrase (longest first) replaced by a placeholder; None if one is absent."""
    out = f" {norm(text)} "
    for i, phrase in sorted(enumerate(phrases), key=lambda p: -len(p[1])):
        if f" {norm(phrase)} " not in out:
            return None
        out = out.replace(f" {norm(phrase)} ", f" <{i}> ", 1)
    return out.strip()


def read_training(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    scenes = [m.groups() for m in (SCENE.search(r["prompt"][0]["content"] or "") for r in rows) if m]
    return len(rows), scenes


def count(tasks, train, names):
    exact = lambda t: norm(t["text"]) in train["sentences"]      # noqa: E731
    obj = lambda t: mask(t["text"], t["contract"]["object"])      # noqa: E731
    both = lambda t: mask(t["text"], t["contract"]["object"], t["contract"]["target"])      # noqa: E731

    def near(t):
        words = frozenset(norm(t["text"]).split())
        return any(len(words & other) >= NEAR * len(words | other) for other in train["word_sets"])

    seen = {t["object_name"] for t in tasks}
    return dict(tasks=len(tasks), distinct_sentences=len({norm(t["text"]) for t in tasks}), exact=sum(exact(t) for t in tasks), near=sum(not exact(t) and near(t) for t in tasks),
                object_swapped=sum(not exact(t) and obj(t) in train["object_masked"] for t in tasks), both_swapped=sum(not exact(t) and both(t) in train["both_masked"] for t in tasks),
                object_phrase_not_in_sentence=sum(obj(t) is None for t in tasks), object_names=len(seen), object_names_in_training=len(seen & names), tasks_with_training_name=sum(t["object_name"] in names for t in tasks))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(DATA.parent / "multi" / "data" / "sft_multi_v1.jsonl"))
    ap.add_argument("--more_sentences", default=str(DATA.parent / "multi" / "data" / "sft_multi_v1_verified.jsonl"), help="rows with a `text` field whose sentences also count as training sentences (the multi-object rows)")
    ap.add_argument("--vote_names", default=str(DATA / "train_names_v12.json"))
    ap.add_argument("--extra", action="append", default=[], help="label=path of one more task file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes", help="write the table as markdown here")
    ap.add_argument("--templates_out", help="write the training sentences with the object phrase masked here (the fresh item generator rejects them)")
    args = ap.parse_args()
    rows, scenes = read_training(args.train)
    sentences = {norm(s) for s, _, _ in scenes}
    more = [norm(json.loads(line)["text"]) for line in Path(args.more_sentences).read_text().splitlines() if line.strip()] if args.more_sentences else []
    sentences |= set(more)          # multi-object training sentences: counted for exact and near matches (they hold several object names, so they are not masked)
    train = dict(sentences=sentences, word_sets={frozenset(s.split()) for s in sentences}, object_masked={mask(s, o) for s, o, _ in scenes} - {None}, both_masked={mask(s, o, t) for s, o, t in scenes} - {None})
    names = set(json.loads(Path(args.vote_names).read_text())["names"])
    if args.templates_out:
        Path(args.templates_out).write_text(json.dumps(dict(note="Task sentences of the training set in lower case with the object phrase replaced by <0>.", training_file=Path(args.train).name, object_masked=sorted(train["object_masked"]))) + "\n")
    table = {}
    for label, path in list(SETS) + [tuple(e.split("=", 1)) for e in args.extra]:
        tasks = [json.loads(line) for line in (DATA / path if "/" not in path else Path(path)).read_text().splitlines() if line.strip()]
        table[label] = count(tasks, train, names)
        buckets = collections.Counter(t.get("bucket") for t in tasks)
        if label in BY_BUCKET or (label not in dict(SETS) and len(buckets) > 1):
            for bucket in sorted(buckets, key=str):
                table[f"{label}: {bucket}"] = count([t for t in tasks if t.get("bucket") == bucket], train, names)
    result = dict(note="Sentences and names only; no model answer and no score.", training_file=Path(args.train).name,
                  near_duplicate=f"not an exact match, and the word-set Jaccard similarity with a training sentence is {NEAR} or more, on sentences in lower case with punctuation removed",
                  object_swapped="not an exact match, and equal to a training sentence once each side's own object phrase is replaced by a placeholder",
                  training=dict(rows=rows, scene_rows=len(scenes), rows_with_no_task_sentence=rows - len(scenes), distinct_sentences=len(sentences), distinct_sentences_object_masked=len(train["object_masked"]),
                                distinct_sentences_both_masked=len(train["both_masked"]), multi_object_sentences=len(more), training_names=len(names)), sets=table)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    lines = ["| Set | " + " | ".join(c.replace("_", " ") for c in COLUMNS) + " |", "|" + "---|" * (len(COLUMNS) + 1)] + [f"| {label} | " + " | ".join(str(v[c]) for c in COLUMNS) + " |" for label, v in table.items()]
    text = "\n".join([f"Training set {result['training_file']}: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in result["training"].items()) + ".", "", *lines, "", f"Near duplicate: {result['near_duplicate']}."]) + "\n"
    if args.notes:
        Path(args.notes).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
