"""Score the two GPU variants run on Hugging Face Jobs against tuned v3's greedy answers: v3 with the few-shot
prompt in front, and v3 at reduced adapter strength (unseen tasks only). Local MuJoCo, saved answers only.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.hf_variants --out scenespec/results/hf_variants_v3.json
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
    prompt = load("hf/a_fewshot_adapter.json")
    scored = {"greedy": score(tasks, greedy, sizes, args.menagerie), "v3_with_fewshot_prompt": score(tasks, prompt, sizes, args.menagerie)}
    first = report(scored, {"v3_with_fewshot_prompt": [k for k in greedy if prompt[k]["greedy"] != greedy[k]["greedy"]]}, tasks)
    unseen = [t for t in tasks if t["bucket"] == "eval_unseen_object"]
    scored, differs = {"greedy": score(unseen, greedy, sizes, args.menagerie)}, {}
    for strength in ("1", "0.75", "0.5"):
        answers = load(f"hf/b_unseen_scale{strength}.json")
        scored[f"strength_{strength}"] = score(unseen, answers, sizes, args.menagerie)
        differs[f"strength_{strength}"] = [k for k in answers if answers[k]["greedy"] != greedy[k]["greedy"]]
    second = report(scored, differs, unseen)
    Path(args.out).write_text(json.dumps(dict(fewshot_prompt_with_adapter=first, adapter_strength_unseen_157=second), indent=1) + "\n")
    for v, e in first.items():
        print(v, "| dev", " ".join(f"{k}={x['percent']} {x['interval95']}" for k, x in e["dev"].items()), "| dev2", " ".join(f"{k}={x['percent']}" for k, x in e["dev2"].items()), "| pooled",
              e["pooled_unseen"]["passes"], e["pooled_unseen"]["object_size_in_range"], e["pooled_unseen"]["all_other_checks_pass"], "| s4", e["stage4"]["dev"]["percent"], e["stage4"]["dev2"]["percent"], "|", e.get("against_greedy", ""))
    for v, e in second.items():
        print(v, "| dev unseen", e["dev"]["unseen_object"]["passed"], e["dev"]["unseen_object"]["percent"], "| dev2", e["dev2"]["all"]["passed"], e["dev2"]["all"]["percent"], "| pooled", e["pooled_unseen"]["passes"],
              e["pooled_unseen"]["object_size_in_range"], e["pooled_unseen"]["all_other_checks_pass"], "|", e.get("against_greedy", ""))


if __name__ == "__main__":
    main()
