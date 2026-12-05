"""The five donor vote, scored once from saved answers on the Mac (rule in DECISIONS.md, 2026-12-05): the current four
donors and the neighbors donor (scenespec/neighbors.py), the same splice, check and chain. Dev is the eval command's
own run, set A the saved-answer job; the neighbors answers come from scenespec/save_neighbors.py. Every subset is
scored for information only. Set B, the test set and the fresh set are never read.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.five_donor --dev <neighbors answers> --set_a <neighbors answers> --out scenespec/results/five_donor_v0.json
"""
import argparse
import collections
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.donor_report import SETS, scene_size
from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.size_vote import reference_free
from scenespec.analysis.variants import DATA, RESULTS, score
from scenespec.geometry import Contract, _in_range
from scenespec.prompt import read_size_line
from scenespec.vote import put_in, vote

FOUR = ("fewshot", "half", "direct", "think")
FIVE = FOUR + ("neighbors",)
WORDS = dict(fewshot="few-shot", half="adapter at 0.5", direct="direct question", think="thinking question", neighbors="neighbors donor")
RULE = {"set A": 165, "dev": 213}
CURRENT = {"set A": 157, "dev": 213}


def one_set(label, neighbors_file, menagerie):
    task_file, size_file, answer_file = SETS[label]
    tasks = [json.loads(line) for line in (DATA / task_file).read_text().splitlines() if line.strip()]
    sizes = json.loads((DATA / size_file).read_text())
    answers = json.loads((RESULTS / answer_file).read_text())["outputs"]
    near = json.loads(Path(neighbors_file).read_text())["outputs"]
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    main = {t["id"]: answers[t["id"]]["greedy"] for t in tasks}
    todo = [t for t in tasks if t["object_name"] not in trained and "donor" in answers[t["id"]] and "size_direct" in answers[t["id"]]]
    assert all(t["id"] in near for t in todo), "a task has no neighbors answer"
    by_id = {t["id"]: t for t in tasks}
    half = {t["id"]: answers[t["id"]]["donor"] for t in todo}
    donor = {t["id"]: dict(half=scene_size(half[t["id"]]), fewshot=scene_size(answers[t["id"]].get("fewshot")), direct=read_size_line(answers[t["id"]]["size_direct"]),
                           think=read_size_line(answers[t["id"]]["size_think"]), neighbors=read_size_line(near[t["id"]]["size_neighbors"]), median=sorted(near[t["id"]]["neighbors_median_m"])) for t in todo}
    ref = lambda key: sizes["objects"].get(by_id[key]["object_name"])      # noqa: E731
    in_range = lambda key, size: bool(size and ref(key)) and all(_in_range(v, lo, hi) for v, lo, hi in zip(size, ref(key)["low"], ref(key)["high"]))      # noqa: E731
    alone = {name: dict(tasks=len(donor), finished=sum(donor[k][d] is not None for k in donor), size_in_range=sum(in_range(k, donor[k][d]) for k in donor))
             for d, name in (("neighbors", "neighbors donor"), ("median", "reference row: median of the 8 neighbors, no model"), ("direct", "direct question, for comparison"))}
    subsets = [c for n in range(1, 6) for c in itertools.combinations(FIVE, n)] + [("median",)]
    voted = {(k, s): vote([donor[k][d] for d in s]) for k in donor for s in subsets}
    proposal = {key: put_in(main[key[0]], v) if v else None for key, v in voted.items()}
    texts = {k: sorted({p for (key, _), p in proposal.items() if key == k and p} | {half[k]}) for k in donor}
    contract = lambda t: Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"])      # noqa: E731
    with ProcessPoolExecutor(10) as pool:
        ok = {key: dict(zip(texts[key], flags)) for key, flags in pool.map(reference_free, [dict(id=t["id"], texts=texts[t["id"]], contract=contract(t), menagerie=menagerie) for t in todo], chunksize=4)}
    versions, picks = {}, {}
    for s in subsets:
        chosen, count = dict(main), collections.Counter()
        for k in donor:
            p = proposal[k, s]
            if p and ok[k][p]:
                chosen[k], step = p, "1: voted size in the full-strength scene"
            elif ok[k][half[k]]:
                chosen[k], step = half[k], "2: strength 0.5 answer as written"
            else:
                step = "3: full-strength answer kept"
            count[step] += 1
        rows = score(tasks, {k: dict(greedy=v, sampled=[]) for k, v in chosen.items()}, sizes, menagerie)
        name = "reference row: median of the 8 neighbors, no model" if s == ("median",) else " + ".join(WORDS[d] for d in s)
        versions[name] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows), voted_size_in_range=sum(in_range(k, voted[k, s]) for k in donor), final_size_in_range=sum(split(rows[k])[0] for k in donor),
                              other_checks_pass=sum(split(rows[k])[1] for k in donor), chain_steps=dict(sorted(count.items())))
        picks[name] = chosen
    return dict(tasks=len(tasks), unseen_name_tasks=len(donor), donors_alone=alone, versions=versions), picks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--set_a", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    five, four = " + ".join(WORDS[d] for d in FIVE), " + ".join(WORDS[d] for d in FOUR)
    out, picks = {}, {}
    for label, file in (("set A", args.set_a), ("dev", args.dev)):
        out[label], picks[label] = one_set(label, file, args.menagerie)
        assert out[label]["versions"][four]["passed"] == CURRENT[label], (label, out[label]["versions"][four]["passed"])
    got = {label: out[label]["versions"][five]["passed"] for label in RULE}
    rule = dict(five_donor_vote=got, needed=RULE, donor_vote=CURRENT, passes=all(got[label] >= RULE[label] for label in RULE))
    result = dict(note="The five donor vote, scored once from saved answers. Real checker, stages 1 to 3. Subsets are information only.", rule=rule, **out)
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    Path(args.out).with_name(Path(args.out).stem + "_picks.json").write_text(json.dumps({label: {five: p[five]} for label, p in picks.items()}) + "\n")
    print(json.dumps(dict(rule=rule, alone={label: out[label]["donors_alone"] for label in out}), indent=1))
    for label in out:
        for name, v in out[label]["versions"].items():
            print(label, "|", name, "|", v["passed"], "of", v["of"], "| voted size in range", v["voted_size_in_range"])


if __name__ == "__main__":
    main()
