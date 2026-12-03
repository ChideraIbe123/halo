"""Build training set v8, one adapter with two views: the v3u rows with the line "view: teacher" at the end of the
prompt, then the v6b rows with "view: self". Rows and answers are unchanged; only the prompt gains the line.
sft_v8_verified.jsonl records each row's view and source.

    python -m scenespec.build_training_set_v8
"""
import collections
import hashlib
import json
from pathlib import Path

from scenespec.prompt import build_prompt

DATA = Path(__file__).parent / "data"


def main():
    load = lambda name: [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]      # noqa: E731
    rows = [dict(row, view=view, from_set=name) for name, view in (("sft_v3u", "teacher"), ("sft_v6b", "self")) for row in load(f"{name}_verified.jsonl")]
    with open(DATA / "sft_v8.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps({"prompt": [{"role": "user", "content": build_prompt(row["text"], row["contract"], view=row["view"])}, {"role": "assistant", "content": json.dumps(row["spec"])}]}) + "\n")
    with open(DATA / "sft_v8_verified.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summary = dict(rows=len(rows), rows_by_view=dict(collections.Counter(r["view"] for r in rows)), rows_by_source=dict(collections.Counter(r["proposer"] for r in rows).most_common()),
                   tasks=len({r["id"] for r in rows}), tasks_in_both_views=len({r["id"] for r in rows if r["view"] == "teacher"} & {r["id"] for r in rows if r["view"] == "self"}),
                   object_names=len({r["object_name"] for r in rows}), names_by_view={v: len({r["object_name"] for r in rows if r["view"] == v}) for v in ("teacher", "self")},
                   sha256=hashlib.sha256((DATA / "sft_v8.jsonl").read_bytes()).hexdigest())
    (DATA / "sft_v8_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
