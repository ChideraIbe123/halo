"""Prompts for the general regression check, clean rerun: 1,000 MMLU test questions and 300 GSM8K test questions drawn
with a fixed seed, plus the 60 open requests of the first run unchanged. The two public datasets are read from
parquet files downloaded beforehand (cais/mmlu all/test, openai/gsm8k main/test). No model is run.

    python -m scenespec.tasks.build_regression_prompts --sets ~/Documents/Halo-Competition/regression_sets
"""
import argparse
import glob
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

DATA = Path(__file__).parents[1] / "data"
SEED, MMLU, GSM8K = 20261203, 1000, 300


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", required=True)
    args = ap.parse_args()
    sets = str(Path(args.sets).expanduser())
    mmlu = pq.read_table(glob.glob(sets + "/mmlu/all/test-*.parquet")[0]).to_pylist()
    gsm8k = pq.read_table(glob.glob(sets + "/gsm8k/main/test-*.parquet")[0]).to_pylist()
    rows = []
    for i in sorted(random.Random(SEED).sample(range(len(mmlu)), MMLU)):
        r = mmlu[i]
        rows.append(dict(id=f"mmlu_{i}", kind="mmlu", subject=r["subject"], gold="ABCD"[r["answer"]],
                         prompt=f"{r['question'].strip()}\n\n" + "\n".join(f"{letter}. {c}" for letter, c in zip("ABCD", r["choices"])) + "\n\nAnswer with the letter of the correct choice only."))
    for i in sorted(random.Random(SEED).sample(range(len(gsm8k)), GSM8K)):
        r = gsm8k[i]
        rows.append(dict(id=f"gsm8k_{i}", kind="gsm8k", gold=r["answer"].split("####")[-1].strip().replace(",", ""),
                         prompt=f"{r['question'].strip()}\n\nSolve it step by step, then give the final number on the last line in the form: Answer: <number>"))
    rows += [r for r in (json.loads(line) for line in (DATA / "regression_prompts_v0.jsonl").read_text().splitlines() if line.strip()) if r["kind"].startswith("open_")]
    assert len(rows) == MMLU + GSM8K + 60 and len({r["id"] for r in rows}) == len(rows)
    (DATA / "regression_prompts_v1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "rows;", len({r["subject"] for r in rows if r["kind"] == "mmlu"}), "MMLU subjects; seed", SEED)


if __name__ == "__main__":
    main()
