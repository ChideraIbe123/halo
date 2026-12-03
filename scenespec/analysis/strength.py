"""Score tuned v3 at adapter strength 0.75 on all 257 dev tasks beside v3 as trained. Saved answers, local MuJoCo.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.strength --out scenespec/results/strength075_v3.json
"""
import argparse
import json
import os
from pathlib import Path

from scenespec.analysis.variants import DATA, RESULTS, report, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    load = lambda name: json.loads((RESULTS / name).read_text())["outputs"]      # noqa: E731
    greedy = {k: dict(greedy=v["greedy"], sampled=[]) for k, v in load("gemma_sft_v3_dev_v0_plus_dev2_samples5_outputs.json").items()}
    scaled = load("gemma_sft_v3_scale075_dev_v0_plus_dev2_outputs.json")
    scored = {"greedy": score(tasks, greedy, sizes, args.menagerie), "strength_0.75": score(tasks, scaled, sizes, args.menagerie)}
    out = report(scored, {"strength_0.75": [k for k in greedy if scaled[k]["greedy"] != greedy[k]["greedy"]]}, tasks)
    for version, rows in scored.items():
        out[version]["pooled_257"] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for v, e in out.items():
        print(v, "| dev", " ".join(f"{g}={x['passed']}/{x['percent']} {x['interval95']}" for g, x in e["dev"].items()), "| dev2", " ".join(f"{g}={x['passed']}/{x['percent']}" for g, x in e["dev2"].items()),
              "| 257:", e["pooled_257"], "| pooled unseen", e["pooled_unseen"]["passes"], e["pooled_unseen"]["object_size_in_range"], e["pooled_unseen"]["all_other_checks_pass"], "| s4", e["stage4"]["dev"]["percent"],
              e["stage4"]["dev2"]["percent"], "|", e.get("against_greedy", ""))


if __name__ == "__main__":
    main()
