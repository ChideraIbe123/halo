"""Report-only, CPU only: the median splice, the last inference variant tested. Rules fixed before scoring.

For object names NOT in training, three object-size estimates are taken: tuned v3's own written size, the few-shot
prompt's written size, and the base model's context hint. Each is sorted, and the median per extent is spliced
into v3's scene with v3's orientation (largest side gets the largest value, and so on). If the spliced scene fails
a reference-free check (bounds, fit, overlap, stage 3), or any of the three estimates is missing, v3's answer is
kept. "hint_splice" is the same with the context hint alone as the spliced size. Training names keep v3's answer.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.median_splice --out scenespec/results/median_splice_v3.json
"""
import argparse
import json
import os
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.hint_check import hint_extents_m
from scenespec.analysis.select_sim import filter_task
from scenespec.analysis.variants import DATA, RESULTS, report, score
from scenespec.geometry import Contract
from scenespec.prompt import clean_hint
from scenespec.spec import SpecError, dump_spec, parse_spec


def with_size(v3_text, sorted_size):
    """v3's spec with `sorted_size` (ascending) put on its sides rank for rank, as JSON text."""
    spec = json.loads(dump_spec(parse_spec(v3_text)))
    order = sorted(range(3), key=lambda k: (spec["object"]["size_m"][k], k))
    for rank, k in enumerate(order):
        spec["object"]["size_m"][k] = round(sorted_size[rank], 4)
    return json.dumps(spec)


def written_size(text):
    try:
        return sorted(parse_spec(text).object.size_m)
    except SpecError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    load = lambda name: json.loads((RESULTS / name).read_text())["outputs"]      # noqa: E731
    v3 = {k: v["greedy"] for k, v in load("gemma_sft_v3_dev_v0_plus_dev2_samples5_outputs.json").items()}
    fewshot = {**load("gemma_base_fewshot_dev_v0_outputs.json"), **load("gemma_base_fewshot_v0_dev2_v0_outputs.json")}
    hints = load("gemma_base_hints_v1_all.json")
    trained = {json.loads(line)["object_name"] for line in (DATA / "sft_v3_verified.jsonl").read_text().splitlines() if line.strip()}
    proposals, notes = {"median_splice": {}, "hint_splice": {}}, dict(tasks_off_training_names=0, an_estimate_is_missing=0)
    for t in tasks:
        key = t["id"]
        if t["object_name"] in trained:
            continue
        notes["tasks_off_training_names"] += 1
        three = [written_size(v3[key]), written_size(fewshot[key]["greedy"]), hint_extents_m(clean_hint(hints[key]["greedy"]))]
        if any(e is None for e in three):
            notes["an_estimate_is_missing"] += 1
            continue
        proposals["median_splice"][key] = with_size(v3[key], [statistics.median(e[k] for e in three) for k in range(3)])
        proposals["hint_splice"][key] = with_size(v3[key], three[2])
    by_id = {t["id"]: t for t in tasks}
    picks = {"greedy": dict(v3)}
    with ProcessPoolExecutor(10) as pool:
        for version, texts in proposals.items():
            jobs = [dict(id=k, texts=[text], contract=Contract(object_name=by_id[k]["object_name"], target_name=by_id[k]["target_name"], **by_id[k]["contract"]), menagerie=args.menagerie) for k, text in texts.items()]
            ok = dict(pool.map(filter_task, jobs, chunksize=4))
            notes[f"{version}_fails_a_reference_free_check"] = sum(not ok[k][0][0] for k in texts)
            picks[version] = {k: (texts[k] if k in texts and ok[k][0][0] else v3[k]) for k in v3}
    scored = {v: score(tasks, {k: dict(greedy=text, sampled=[]) for k, text in chosen.items()}, sizes, args.menagerie) for v, chosen in picks.items()}
    differs = {v: [k for k in v3 if picks[v][k] != v3[k]] for v in proposals}
    out = dict(notes=notes, versions=report(scored, differs, tasks))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for v, e in out["versions"].items():
        print(v, "| dev", " ".join(f"{g}={x['passed']}/{x['percent']}" for g, x in e["dev"].items()), "| dev2", " ".join(f"{g}={x['passed']}/{x['percent']}" for g, x in e["dev2"].items()), "| pooled",
              e["pooled_unseen"]["passes"], e["pooled_unseen"]["object_size_in_range"], e["pooled_unseen"]["all_other_checks_pass"], "| s4", e["stage4"]["dev"]["percent"], e["stage4"]["dev2"]["percent"], "|", e.get("against_greedy", ""))
    print(json.dumps(notes))


if __name__ == "__main__":
    main()
