"""Report-only: score a model's answers to the reworded dev sentences (scenespec/tasks/build_rewordings.py) against
the same references, next to its answers to the original sentences. The scorer's support test reads the original
sentence; only the wording the model saw differs.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.wording_check --reworded <answers> --original <answers> --out <result.json>
"""
import argparse
import collections
import json
import os
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.variants import DATA, score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("reworded", "original", "out"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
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
