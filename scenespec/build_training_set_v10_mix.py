"""Training set v10: the v3u rows plus the broad rows, minus two groups (participant's rule, 2026-12-03, night).

Group 1: rows of a phrase-keyed name whose label lies outside the reviewed range of its head noun.
Group 2: rows of every name whose label has an extent under 0.5 cm.

The row files are large and stay out of git (scenespec/data/sft_v10*.jsonl); the summary and the list of training
names are committed. No model is run and nothing is scored.

    python -m scenespec.build_training_set_v10_mix --broad ~/Documents/Halo-Competition/broad_v10/sft_broad_v10_verified.jsonl
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

from scenespec.large_files import ensure
from scenespec.prompt import build_prompt

DATA = Path(__file__).parent / "data"
MIN_CM = 0.5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--broad", required=True)
    args = ap.parse_args()
    read = lambda path: [json.loads(line) for line in Path(path).expanduser().read_text().splitlines() if line.strip()]      # noqa: E731
    v3u, v3u_rows, broad = read(DATA / "sft_v3u_verified.jsonl"), read(ensure(DATA / "sft_v3u.jsonl")), read(args.broad)
    labels = {r["name"]: r for r in json.loads((DATA / "broad_v10_labels.json").read_text())["names"]}
    fresh = json.loads((DATA / "fresh_v0_names.json").read_text())["names"]
    groups, kept = collections.defaultdict(list), []
    for row in broad:
        label = labels[row["object_name"]]
        outside, small = label.get("inside_head_noun_range") is False, min(label["label_cm"]) < MIN_CM
        group = "both groups" if outside and small else "phrase-keyed, label outside the head noun's reviewed range" if outside else "label has an extent under 0.5 cm" if small else "kept"
        groups[group].append(row)
        if group == "kept":
            kept.append(row)
    assert not {r["object_name"] for r in kept} & set(fresh)
    rows = v3u_rows + [{"prompt": [{"role": "user", "content": build_prompt(r["text"], r["contract"])}, {"role": "assistant", "content": json.dumps(r["spec"])}]} for r in kept]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (DATA / "sft_v10.jsonl").write_text(text)
    (DATA / "sft_v10_verified.jsonl").write_text("".join(json.dumps(r) + "\n" for r in v3u + kept))
    names_v3u, names_broad = {r["object_name"] for r in v3u}, {r["object_name"] for r in kept}
    (DATA / "train_names_v10.json").write_text(json.dumps(sorted(names_v3u | names_broad)) + "\n")
    count = lambda rs: dict(rows=len(rs), names=len({r["object_name"] for r in rs}))      # noqa: E731
    per_name = collections.Counter(r["object_name"] for r in kept)
    summary = dict(v3u=count(v3u), broad_before=count(broad), broad_by_group={g: count(rs) for g, rs in sorted(groups.items())},
                   broad_kept_by_key={key: count([r for r in kept if labels[r["object_name"]]["keyed_by"] == key]) for key in ("head noun", "phrase")},
                   broad_kept_phrase_keyed_without_a_head_noun_range=count([r for r in kept if labels[r["object_name"]]["keyed_by"] == "phrase" and "inside_head_noun_range" not in labels[r["object_name"]]]),
                   total=dict(rows=len(rows), names=len(names_v3u | names_broad), names_in_both=len(names_v3u & names_broad)),
                   broad_rows_per_name=dict(sorted(collections.Counter(per_name.values()).items())), new_wording_rows=sum(bool(r.get("new_wording")) for r in kept),
                   sha256=hashlib.sha256(text.encode()).hexdigest())
    (DATA / "sft_v10_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
