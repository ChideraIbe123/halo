"""Report-only, CPU only: overlap between the task sentences of training sets and of the eval sets. Text and names
only; no model answer of any eval task is read, and no set is changed.

Per eval set and bucket, the number of eval tasks whose sentence
  exact      equals a training sentence after lowercasing and collapsing spaces
  name_only  equals a training sentence once each side's object phrase is replaced by a placeholder, while the
             sentences themselves differ (same wording, another object)
  same_triple  shares its object name, target name and relation with a training task

    python -m scenespec.analysis.overlap_audit --out scenespec/results/overlap_audit_v0.json
"""
import argparse
import collections
import json
import re
from pathlib import Path

DATA = Path(__file__).parents[1] / "data"
TRAIN = {"v3u": "sft_v3u_verified.jsonl", "v6b": "sft_v6b_verified.jsonl"}
EVAL = {"dev": "dev_v0.jsonl", "dev2": "dev2_v0.jsonl", "test": "test_v0.jsonl"}


def clean(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def blank(task):
    """The sentence with its object phrase replaced by a placeholder; None when the phrase is not in the sentence."""
    text = clean(task["text"])
    for phrase in (clean(task["contract"]["object"]), task["object_name"]):
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            return re.sub(rf"\b{re.escape(phrase)}\b", "<object>", text, count=1)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = lambda file: [json.loads(line) for line in (DATA / file).read_text().splitlines() if line.strip()]      # noqa: E731
    out = {}
    for label, file in TRAIN.items():
        train = {r["id"]: r for r in rows(file)}.values()          # one entry per training task; a task can have several rows
        exact, blanks, triples, names = {clean(t["text"]) for t in train}, {blank(t) for t in train} - {None}, {(t["object_name"], t["target_name"], t["contract"]["relation"]) for t in train}, {t["object_name"] for t in train}
        out[label] = dict(training_tasks=len(train), distinct_sentences=len(exact), sets={})
        for which, eval_file in EVAL.items():
            table = collections.defaultdict(lambda: collections.Counter())
            examples = collections.defaultdict(list)
            for t in rows(eval_file):
                bucket = t["bucket"] + (", swapped sentence" if t.get("synthetic") else ", real sentence" if "synthetic" in t else "")
                c = table[bucket]
                is_exact = clean(t["text"]) in exact
                name_only = not is_exact and blank(t) in blanks
                triple = (t["object_name"], t["target_name"], t["contract"]["relation"]) in triples
                c["tasks"] += 1
                c["exact"] += is_exact
                c["name_only"] += name_only
                c["same_triple"] += triple
                c["object_name_in_training"] += t["object_name"] in names
                c["none_of_the_three"] += not (is_exact or name_only or triple)
                if is_exact and which != "test" and len(examples[bucket]) < 3:
                    examples[bucket].append(t["text"])
            out[label]["sets"][which] = {b: dict(c) for b, c in sorted(table.items())}
            out[label]["sets"][which + "_exact_examples"] = dict(examples)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for label, e in out.items():
        print(label, e["training_tasks"], e["distinct_sentences"])
        for which in EVAL:
            for b, c in e["sets"][which].items():
                print("  ", which, b, c)
        print("   examples", {k: v for k, v in e["sets"].items() if k.endswith("examples")})


if __name__ == "__main__":
    main()
