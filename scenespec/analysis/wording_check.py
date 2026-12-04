"""Report-only: score a model's answers to the reworded dev sentences (scenespec/tasks/build_rewordings.py) against
the same references, next to its answers to the original sentences. The scorer's support test reads the original
sentence; only the wording the model saw differs.

With --donor (the same adapter's answers to the reworded sentences at reduced strength) and --names (its training
names) the self-splice with chain is built on the reworded answers and scored too.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.wording_check --reworded <answers> --original <answers> --out <result.json> [--donor <answers> --names <names.json> --original_spliced <picks.json::key>]
"""
import argparse
import collections
import json
import os
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.size_vote import reference_free
from scenespec.analysis.variants import DATA, score, spliced
from scenespec.geometry import Contract


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("reworded", "original", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    ap.add_argument("--donor", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--original_spliced", default="", help="picks file::key holding the self-splice answers to the original sentences")
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    rows = [json.loads(line) for line in (DATA / "dev_reworded_v0.jsonl").read_text().splitlines() if line.strip()]
    new, old = (json.loads(Path(f).read_text())["outputs"] for f in (args.reworded, args.original))
    tasks = [dict(r, text=r["original_text"], which="dev2" if "dev2" in r["original_id"] else "dev") for r in rows]
    originals = [json.loads(line) for line in (DATA / "dev_v0_plus_dev2_v0.jsonl").read_text().splitlines() if line.strip()]
    res = score(tasks, {t["id"]: dict(greedy=new[t["id"]]["greedy"], sampled=[]) for t in tasks}, sizes, args.menagerie)
    base = score(originals, {t["id"]: dict(greedy=old[t["id"]]["greedy"], sampled=[]) for t in originals}, sizes, args.menagerie)

    def table(pairs):
        p = lambda test: sum(r["passed"] is True for t, r in pairs if test(t, r))      # noqa: E731
        unseen = [r for t, r in pairs if r["group"] == "unseen_object"]
        return dict(dev_all=p(lambda t, r: t["which"] == "dev"), seen=p(lambda t, r: r["group"] == "seen_object"), unseen_object=p(lambda t, r: t["which"] == "dev" and r["group"] == "unseen_object"),
                    unseen_pair=p(lambda t, r: r["group"] == "unseen_pair"), dev2=p(lambda t, r: t["which"] == "dev2"), pooled=p(lambda t, r: True),
                    unseen_size_in_range=sum(split(r)[0] for r in unseen), unseen_other_checks_pass=sum(split(r)[1] for r in unseen))

    which = {t["id"]: "dev2" if "dev2" in t["id"] else "dev" for t in originals}
    out = {"original sentences": table([(dict(t, which=which[t["id"]]), base[t["id"]]) for t in originals])}
    for k in (1, 2):
        out[f"rewording {k}"] = table([(t, res[t["id"]]) for t in tasks if t["id"].endswith(f"__r{k}")])
    if args.donor:
        donor, trained = json.loads(Path(args.donor).read_text())["outputs"], set(json.loads(Path(args.names).read_text())["names"])
        todo = [t for t in tasks if t["object_name"] not in trained and t["id"] in donor]
        proposal = {t["id"]: spliced(new[t["id"]]["greedy"], donor[t["id"]]["greedy"]) for t in todo}
        with ProcessPoolExecutor(10) as pool:
            ok = dict(pool.map(reference_free, [dict(id=t["id"], texts=[proposal[t["id"]] or "", donor[t["id"]]["greedy"]], contract=Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"]),
                                                    menagerie=args.menagerie) for t in todo], chunksize=4))
        chosen, steps = {t["id"]: new[t["id"]]["greedy"] for t in tasks}, collections.Counter()
        for t in todo:
            first, second = ok[t["id"]]
            if first:
                chosen[t["id"]] = proposal[t["id"]]
            elif second:
                chosen[t["id"]] = donor[t["id"]]["greedy"]
            steps["spliced scene" if first else "donor answer as written" if second else "full-strength answer kept"] += 1
        res2 = score(tasks, {k: dict(greedy=v, sampled=[]) for k, v in chosen.items()}, sizes, args.menagerie)
        if args.original_spliced:
            path, _, key = args.original_spliced.partition("::")
            picked = json.loads(Path(path).read_text())[key]
            base2 = score(originals, {t["id"]: dict(greedy=picked[t["id"]], sampled=[]) for t in originals}, sizes, args.menagerie)
            out["original sentences, self-splice"] = table([(dict(t, which=which[t["id"]]), base2[t["id"]]) for t in originals])
        for k in (1, 2):
            out[f"rewording {k}, self-splice"] = table([(t, res2[t["id"]]) for t in tasks if t["id"].endswith(f"__r{k}")])
        out["self_splice_steps"] = dict(steps, not_touched=len(tasks) - len(todo))
    by = collections.defaultdict(list)
    for t in tasks:
        by[t["original_id"]].append(res[t["id"]]["passed"] is True)
    name = {t["id"]: t["object_name"] for t in originals}
    lost = [i for i, flags in by.items() if base[i]["passed"] is True and not all(flags)]
    out["changes"] = dict(tasks=len(by), pass_to_fail_on_either_rewording=len(lost), pass_to_fail_on_both=sum(base[i]["passed"] is True and not any(f) for i, f in by.items()),
                          fail_to_pass_on_either_rewording=sum(base[i]["passed"] is not True and any(f) for i, f in by.items()),
                          answers_identical_to_the_original_answer=sum(new[t["id"]]["greedy"] == old[t["original_id"]]["greedy"] for t in tasks), reworded_sentences=len(tasks),
                          pass_to_fail_by_group=dict(collections.Counter(base[i]["group"] for i in lost)), pass_to_fail_names=dict(collections.Counter(name[i] for i in lost).most_common(10)))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
