"""How alike the layouts of written scenes are, from saved answers only (no model, no simulator).

Per writer, over the answers that parse as a scene spec: the share whose object position is that writer's most
common object position, the same for the target position, and the share with yaw 0.

    python -m scenespec.policy.sameness --out scenespec/results/layout_sameness_v0.json --material competition/writeup_material [--scale <scale run scenes.jsonl>]
"""
import argparse
import collections
import csv
import json
from pathlib import Path

from scenespec.spec import SpecError, parse_spec

RESULTS = Path(__file__).parents[1] / "results"
GEN6, GEN8 = "1,000 generated items, seed 20261206", "1,000 generated items, seed 20261208"
ROWS = (("Base Gemma, plain prompt", GEN6, "modal/m_gen_base.json", "greedy"),
        ("Base Gemma, few-shot prompt (saved for the unseen names only)", GEN6, "modal/m_gen_ours.json", "fewshot"),
        ("Our model: v11 adapter alone", GEN6, "modal/m_gen_ours.json", "greedy"),
        ("Our model: v11 adapter with the donor vote", GEN6, "modal/m_gen_ours.json", "donor_vote"),
        ("gpt-6.2-sol, plain prompt", GEN6, "frontier_sol_plain_gen1000_outputs.json", "greedy"),
        ("gpt-6.2-sol, few-shot prompt", GEN6, "frontier_sol_fewshot_v1_gen1000_outputs.json", "greedy"),
        ("grok-4.7, plain prompt", GEN6, "frontier_grok_plain_gen1000_outputs.json", "greedy"),
        ("grok-4.7, few-shot prompt", GEN6, "frontier_grok_fewshot_v1_gen1000_outputs.json", "greedy"),
        ("Our current entry, with the donor vote", GEN8, "modal/m_gate_g8.json", "donor_vote"))


def measure(texts):
    specs = []
    for text in texts:
        try:
            specs.append(parse_spec(text or ""))
        except SpecError:
            pass
    if not specs:
        return dict(answers=len(texts), parsable=0)
    obj, target = collections.Counter(s.object.xy_m for s in specs), collections.Counter(s.target.xy_m for s in specs)
    share = lambda n: round(100 * n / len(specs), 1)      # noqa: E731
    return dict(answers=len(texts), parsable=len(specs), most_common_object_position=list(obj.most_common(1)[0][0]), object_position_share_percent=share(obj.most_common(1)[0][1]), distinct_object_positions=len(obj),
                most_common_target_position=list(target.most_common(1)[0][0]), target_position_share_percent=share(target.most_common(1)[0][1]), distinct_target_positions=len(target),
                yaw_0_share_percent=share(sum(s.object.yaw_rad == 0 for s in specs)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--material", required=True)
    ap.add_argument("--scale", default="", help="the scale run's scenes.jsonl, for one more row")
    args = ap.parse_args()
    table = []
    for writer, items, file, field in ROWS:
        saved = json.loads((RESULTS / file).read_text())
        texts = [v["greedy"] for v in saved["donor_vote"]["donor_vote_outputs"].values()] if field == "donor_vote" else [v[field] for v in saved["outputs"].values() if field in v]
        table.append(dict(writer=writer, items=items, source="scenespec/results/" + file, **measure(texts)))
    if args.scale:
        rows = [json.loads(line) for line in Path(args.scale).read_text().splitlines() if line.strip()]
        table.append(dict(writer="Our model: v11 adapter with the donor vote", items="6,000 scale run sentences", source="the scale run's scenes.jsonl (private dataset repo, scenes_v0/)", **measure([r["spec"] for r in rows])))
    Path(args.out).write_text(json.dumps(dict(note="Layout sameness of written scenes, from saved answers. Only answers that parse as a scene spec are counted. Positions are compared as written (x, y in metres).", rows=table), indent=1) + "\n")
    header = ["writer", "items", "parsable answers", "most common object position", "share with it, percent", "most common target position", "share with it, percent", "share with yaw 0, percent"]
    lines = [[r["writer"], r["items"], f'{r["parsable"]} of {r["answers"]}', str(tuple(r["most_common_object_position"])), r["object_position_share_percent"], str(tuple(r["most_common_target_position"])), r["target_position_share_percent"], r["yaw_0_share_percent"]] for r in table]
    material = Path(args.material)
    with open(material / "16_layout_sameness.csv", "w", newline="") as file:
        csv.writer(file).writerows([header] + lines)
    text = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(v) for v in line) + " |" for line in lines]
    text += ["", "Where the scenes came from: saved answers of each writer to the same task sentences; no scene was filtered by a check. Base Gemma's few-shot answers are saved only for the 500 items with unseen names.",
             "Source: scenespec/results/layout_sameness_v0.json (scenespec/policy/sameness.py)."]
    (material / "16_layout_sameness.md").write_text("\n".join(text) + "\n")
    for r in table:
        print(r["writer"], "|", r["items"], "|", r["parsable"], r["answers"], r["most_common_object_position"], r["object_position_share_percent"], r["most_common_target_position"], r["target_position_share_percent"], r["yaw_0_share_percent"])


if __name__ == "__main__":
    main()
