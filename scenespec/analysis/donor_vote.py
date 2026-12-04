"""Report-only, CPU only, saved answers only: the donor vote. The object size that goes into the adapter's
full-strength scene is the per-rank median over several donors (two middle values: their geometric mean), instead of
the one donor of the self-splice. Then the same splice, reference-free check and chain as the self-splice
(scenespec/vote.py), for object names not in the training list only. No reference size is used to build any version.

Donors: fewshot (base model, few-shot v0 prompt), half (the adapter at strength 0.5), direct (base model, the size
question of scenespec/prompt.py, thinking off), think (the same question, thinking on), full (the adapter itself).
A scene donor counts when its answer parses as a scene; a size-question donor when its answer holds three sizes
(thinking: only when the thought channel closed inside the token limit).

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.donor_vote --direct <answers> --think <answers> --out <result.json>
"""
import argparse
import collections
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.size_vote import reference_free
from scenespec.analysis.variants import DATA, RESULTS, score
from scenespec.geometry import Contract, _in_range
from scenespec.prompt import read_size_line
from scenespec.spec import SpecError, parse_spec
from scenespec.vote import put_in, vote

RULE_DONORS = ("fewshot", "half", "direct", "think")
OFFICIAL = dict(dev_unseen_object=62, dev2=52, pooled=207)


def scene_size(text):
    try:
        return sorted(parse_spec(text or "").object.size_m)
    except SpecError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direct", required=True)
    ap.add_argument("--think", required=True)
    ap.add_argument("--think_limit", type=int, default=4096)
    ap.add_argument("--main", default="hf/d_dev.json", help="the adapter's full-strength answers, under scenespec/results")
    ap.add_argument("--half", default="hf/x_d_all_scale0.5.json", help="the same adapter's answers at strength 0.5")
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    by_id = {t["id"]: t for t in tasks}
    outputs = lambda path: json.loads(Path(path).read_text())["outputs"]      # noqa: E731
    greedy = lambda *names: {k: v["greedy"] for name in names for k, v in outputs(RESULTS / name).items()}      # noqa: E731
    main_answers, half = greedy(args.main), greedy(args.half)
    fewshot = greedy("gemma_base_fewshot_dev_v0_outputs.json", "gemma_base_fewshot_v0_dev2_v0_outputs.json")
    direct, think = outputs(args.direct), outputs(args.think)
    finished = {k: "<channel|>" in v.get("raw", "") and v.get("new_tokens", 0) < args.think_limit for k, v in think.items()}
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    todo = [t for t in tasks if t["object_name"] not in trained]
    donor = {t["id"]: dict(fewshot=scene_size(fewshot.get(t["id"])), half=scene_size(half.get(t["id"])), full=scene_size(main_answers[t["id"]]),
                           direct=read_size_line(direct[t["id"]]["greedy"]) if t["id"] in direct else None,
                           think=read_size_line(think[t["id"]]["greedy"]) if finished.get(t["id"]) else None) for t in todo}
    subsets = [c for n in range(1, 5) for c in itertools.combinations(RULE_DONORS, n)] + [RULE_DONORS + ("full",)]
    proposal = {(key, s): (lambda voted: put_in(main_answers[key], voted) if voted else None)(vote([donor[key][d] for d in s])) for key in donor for s in subsets}
    texts = {key: sorted({p for (k, s), p in proposal.items() if k == key and p} | {half[key]}) for key in donor}
    contract = lambda t: Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"])      # noqa: E731
    with ProcessPoolExecutor(10) as pool:
        ok = {key: dict(zip(texts[key], flags)) for key, flags in pool.map(reference_free, [dict(id=t["id"], texts=texts[t["id"]], contract=contract(t), menagerie=args.menagerie) for t in todo], chunksize=4)}
    picks, steps = {"adapter alone": dict(main_answers)}, {}
    for s in subsets:
        chosen, count = dict(main_answers), collections.Counter()
        for key in donor:
            p = proposal[key, s]
            if p and ok[key][p]:
                chosen[key], step = p, "1: voted size in the full-strength scene"
            elif ok[key][half[key]]:
                chosen[key], step = half[key], "2: strength 0.5 answer as written"
            else:
                step = "3: full-strength answer kept"
            count[step] += 1
        picks["+".join(s)], steps["+".join(s)] = chosen, dict(sorted(count.items()))
    versions = {}
    for label, chosen in picks.items():
        rows = score(tasks, {k: dict(greedy=v, sampled=[]) for k, v in chosen.items()}, sizes, args.menagerie)
        passed = lambda test: sum(r["passed"] is True for k, r in rows.items() if test(by_id[k], r))      # noqa: E731,B023
        unseen = [r for r in rows.values() if r["group"] == "unseen_object"]
        versions[label] = dict(pooled=passed(lambda t, r: True), dev_all=passed(lambda t, r: t["which"] == "dev"), dev_seen=passed(lambda t, r: t["which"] == "dev" and r["group"] == "seen_object"),
                               dev_unseen_object=passed(lambda t, r: t["which"] == "dev" and r["group"] == "unseen_object"), dev_unseen_pair=passed(lambda t, r: r["group"] == "unseen_pair"),
                               dev2=passed(lambda t, r: t["which"] == "dev2"), unseen_size_in_range=sum(split(r)[0] for r in unseen), unseen_other_checks_pass=sum(split(r)[1] for r in unseen), chain_steps=steps.get(label))
    unseen_ids = [k for k in (json.loads(line)["id"] for line in (DATA / "unseen_pooled_v0.jsonl").read_text().splitlines() if line.strip()) if k in donor]

    def in_range(key, size):
        ref = sizes["objects"].get(by_id[key]["object_name"])
        return bool(size and ref) and all(_in_range(v, lo, hi) for v, lo, hi in zip(size, ref["low"], ref["high"]))

    alone = {d: dict(tasks=len(unseen_ids), finished=sum(donor[k][d] is not None for k in unseen_ids), size_in_range=sum(in_range(k, donor[k][d]) for k in unseen_ids)) for d in RULE_DONORS + ("full",)}
    alone["median of the four"] = dict(tasks=len(unseen_ids), finished=sum(vote([donor[k][d] for d in RULE_DONORS]) is not None for k in unseen_ids),
                                       size_in_range=sum(in_range(k, vote([donor[k][d] for d in RULE_DONORS])) for k in unseen_ids))
    e = versions["+".join(RULE_DONORS)]
    rule = dict(beats_official_on_dev_unseen_object=e["dev_unseen_object"] > OFFICIAL["dev_unseen_object"], not_below_official_on_dev2=e["dev2"] >= OFFICIAL["dev2"], ahead_on_pooled_by=e["pooled"] - OFFICIAL["pooled"])
    rule["meets_rule"] = bool(rule["beats_official_on_dev_unseen_object"] and rule["not_below_official_on_dev2"] and rule["ahead_on_pooled_by"] >= 8)
    think_tokens = sorted(v.get("new_tokens", 0) for v in think.values())
    out = dict(note="Report only. Saved greedy answers; real checker, stages 1 to 3; no reference size is used to build any version.", official=OFFICIAL, rule=rule, donors_alone_on_unseen_tasks=alone,
               thinking=dict(tasks=len(think), finished=sum(finished.values()), with_three_sizes=sum(donor[k]["think"] is not None for k in donor if k in think), median_new_tokens=think_tokens[len(think_tokens) // 2] if think_tokens else None,
                             limit=args.think_limit), versions=versions)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    Path(args.out).with_name(Path(args.out).stem + "_picks.json").write_text(json.dumps(picks) + "\n")
    print(json.dumps(dict(rule=rule, alone=alone, thinking=out["thinking"]), indent=1))
    for label, v in versions.items():
        print(label, "|", {k: x for k, x in v.items() if k != "chain_steps"}, "|", v["chain_steps"] or "")


if __name__ == "__main__":
    main()
