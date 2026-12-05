"""TRIAL ONLY: score the second model's saved dev answers with the eval command's own checker (stages 1 to 3) and its
self-splice. Also, for information, the base rows with a code fence around the JSON removed.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.trial.score_second --answers <answers.json> --out <result.json>
"""
import argparse
import json
import os
import re
import warnings
from pathlib import Path

from scenespec import simcheck
from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.variants import DATA, score
from scenespec.eval import self_spliced_answers


def unfenced(text):
    found = re.search(r"```(?:json)?\s*(.*?)\s*```", text or "", re.S)
    return found.group(1) if found else text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    sim = lambda spec, relation: simcheck.check_sim(spec, relation, Path(args.menagerie))      # noqa: E731
    tasks = [json.loads(line) for line in (DATA / "dev_v0_plus_dev2_v0.jsonl").read_text().splitlines() if line.strip()]
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    names = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    saved = json.loads(Path(args.answers).read_text())
    answers = saved["outputs"]
    spliced, steps = self_spliced_answers(tasks, answers, names, sim)
    versions = {"base, plain prompt": {k: v["base"] for k, v in answers.items()}, "base, few-shot v0": {k: v["fewshot"] for k, v in answers.items()},
                "tuned alone": {k: v["greedy"] for k, v in answers.items()}, "tuned, self-splice": {k: v["greedy"] for k, v in spliced.items()},
                "base, plain prompt, code fence removed (information)": {k: unfenced(v["base"]) for k, v in answers.items()},
                "base, few-shot v0, code fence removed (information)": {k: unfenced(v["fewshot"]) for k, v in answers.items()}}
    table = {}
    for label, chosen in versions.items():
        rows = score(tasks, {k: dict(greedy=v, sampled=[]) for k, v in chosen.items()}, sizes, args.menagerie)
        unseen = [r for r in rows.values() if r["group"] == "unseen_object"]
        table[label] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows), unseen_object_passed=sum(r["passed"] is True for r in unseen), unseen_object_tasks=len(unseen),
                            unseen_size_in_range=sum(split(r)[0] for r in unseen), unseen_other_checks_pass=sum(split(r)[1] for r in unseen))
    out = dict(note="Trial only. Saved greedy answers; real checker, stages 1 to 3.", model=saved["model"], seconds=saved["seconds"], scaling_check=saved["scaling_check"], gpu_peak_gb=saved.get("gpu_peak_gb"), self_splice_steps=steps, table=table)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
