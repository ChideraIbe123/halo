"""Score one saved set of greedy answers on all 257 dev tasks beside a reference model's (tuned v3 as trained unless
--reference names another answer file; the reference is the "greedy" entry of the output). Local MuJoCo.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.compare_models --answers scenespec/results/hf/d_dev.json --label uncapped --out <result.json>
"""
import argparse
import collections
import json
import os
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.variants import DATA, RESULTS, report, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("answers", "label", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--reference", default=str(RESULTS / "gemma_sft_v3_dev_v0_plus_dev2_samples5_outputs.json"), help="answer file of the reference model")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    greedy = {k: dict(greedy=v["greedy"], sampled=[]) for k, v in json.loads(Path(args.reference).read_text())["outputs"].items()}
    other = json.loads(Path(args.answers).read_text())["outputs"]
    scored = {"greedy": score(tasks, greedy, sizes, args.menagerie), args.label: score(tasks, other, sizes, args.menagerie)}
    out = report(scored, {args.label: [k for k in greedy if other[k]["greedy"] != greedy[k]["greedy"]]}, tasks)
    for version, rows in scored.items():
        out[version]["pooled_257"] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows))
    names = collections.defaultdict(list)
    for task in tasks:
        if scored["greedy"][task["id"]]["group"] == "unseen_object":
            names[task["object_name"]].append(task["id"])
    out["unseen_names"] = {name: dict(tasks=len(ids), **{version: dict(passed=sum(rows[i]["passed"] is True for i in ids), size_in_range=sum(split(rows[i])[0] for i in ids)) for version, rows in scored.items()})
                           for name, ids in sorted(names.items())}
    out["reference"] = args.reference
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for v, e in out.items():
        if v not in scored:
            continue
        print(v, "| dev", " ".join(f"{g}={x['passed']}/{x['percent']} {x['interval95']}" for g, x in e["dev"].items()), "| dev2", " ".join(f"{g}={x['passed']}/{x['percent']}" for g, x in e["dev2"].items()),
              "| 257:", e["pooled_257"], "| pooled unseen", e["pooled_unseen"]["passes"], e["pooled_unseen"]["object_size_in_range"], e["pooled_unseen"]["all_other_checks_pass"], "| s4", e["stage4"]["dev"]["percent"],
              e["stage4"]["dev2"]["percent"], "|", e.get("against_greedy", ""))


if __name__ == "__main__":
    main()
