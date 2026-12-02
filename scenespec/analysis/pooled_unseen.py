"""Report-only: the two unseen-name sets pooled (unseen objects of dev_v0 and all of dev2_v0), per method. Passes
with intervals, names each method leads on, a per-name table, and each answer split into two checks: is the object
size inside its range, and do all the other checks pass. Reads saved result files only.

"Other checks" are strict JSON and bounds (stage 1) and the stage 2 checks other than the object's size. Stage 3
runs only after all of stage 2 passes, so it is counted when it ran and left out when the size check stopped it.

    python -m scenespec.analysis.pooled_unseen --out scenespec/results/pooled_unseen_v3.json
"""
import argparse
import collections
import json
from pathlib import Path

from scenespec.run_pilot import wilson

R = "scenespec/results/"
METHODS = {"tuned_v4_two_pass": ("dev_v0_strict3_gemma_sft_v4_greedy", "dev2_v0_gemma_sft_v4_greedy"), "tuned_v3": ("dev_v0_strict3_gemma_sft_v3_greedy", "dev2_v0_gemma_sft_v3_greedy"), "tuned_v2": ("dev_v0_strict3_gemma_sft_v2_greedy", "dev2_v0_gemma_sft_v2_greedy"),
           "fewshot_earlier": ("dev_v0_strict3_gemma_fewshot_v0_greedy", "dev2_v0_gemma_fewshot_v0_greedy")}
WORDS = {"object_size_plausible": "object size", "target_size_plausible": "target size", "object_fits_target": "does not fit", "not_in_goal_at_start": "overlap at start",
         "graspable_width": "too wide to grasp", "kind_matches_relation": "wrong target kind"}


def split(row):
    """(object size inside its range, every other check passes) for one answer."""
    if not row["stage1"]:
        return False, False
    size = row["checks"].get("object_size_plausible") is True
    return size, all(ok is True for name, ok in row["checks"].items() if name != "object_size_plausible")


def failed(row):
    if not row["stage1"]:
        return ["out of bounds" if row["reason"] == "stage1:out_of_bounds" else "not valid JSON"]
    return [WORDS.get(k, k) for k, ok in row["checks"].items() if ok is not True]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    names = {}
    for file in ("scenespec/data/dev_v0.jsonl", "scenespec/data/dev2_v0.jsonl"):
        for line in Path(file).read_text().splitlines():
            task = json.loads(line)
            names[task["id"]] = (task["object_name"], "dev2" if "dev2" in file else "dev")
    rate = lambda p, n: dict(passed=p, of=n, percent=round(100 * p / n, 1), interval95=wilson(p, n))      # noqa: E731
    out, per_name = {}, collections.defaultdict(dict)
    for method, files in METHODS.items():
        rows = [r for f in files for r in json.loads(Path(R + f + ".json").read_text())["results"] if r["unsupported"] is None and r["group"] == "unseen_object"]
        splits = [split(r) for r in rows]
        by = collections.defaultdict(list)
        for r in rows:
            by[names[r["id"]]].append(r)
        out[method] = dict(tasks=len(rows), names=len(by), passed=rate(sum(r["passed"] is True for r in rows), len(rows)),
                           by_set={s: rate(sum(r["passed"] is True for r in rows if names[r["id"]][1] == s), sum(names[r["id"]][1] == s for r in rows)) for s in ("dev", "dev2")},
                           object_size_in_range=rate(sum(a for a, _ in splits), len(rows)), all_other_checks_pass=rate(sum(b for _, b in splits), len(rows)),
                           size_ok_but_other_fails=sum(a and not b for a, b in splits), other_ok_but_size_fails=sum(b and not a for a, b in splits), both_fail=sum(not a and not b for a, b in splits))
        for (name, which), group in by.items():
            sizes = collections.Counter(tuple(r["against_reference"]["object_sorted_m"]) for r in group if r["against_reference"])
            ref = next((r["against_reference"] for r in group if r["against_reference"]), None)
            per_name[name][method] = dict(set=which, tasks=len(group), passed=sum(r["passed"] is True for r in group), size_ok=sum(split(r)[0] for r in group), other_ok=sum(split(r)[1] for r in group),
                                          most_common_size_m=list(sizes.most_common(1)[0][0]) if sizes else None, written_that_way=sizes.most_common(1)[0][1] if sizes else 0,
                                          failed_checks=dict(collections.Counter(c for r in group if not r["passed"] for c in failed(r)).most_common()),
                                          reference=[ref["object_reference_low"], ref["object_reference_high"]] if ref else None)
    leads = collections.Counter()
    for name, by_method in per_name.items():
        best = max(v["passed"] for v in by_method.values())
        winners = [m for m, v in by_method.items() if v["passed"] == best]
        leads[winners[0] if len(winners) == 1 else "tied for the lead"] += 1
    Path(args.out).write_text(json.dumps(dict(methods=out, names_led=dict(leads), per_name=per_name), indent=1) + "\n")
    for method, v in out.items():
        print(method, v["tasks"], v["names"], "| pass", v["passed"], "| size ok", v["object_size_in_range"], "| other ok", v["all_other_checks_pass"],
              "| size ok, other fails", v["size_ok_but_other_fails"], "| other ok, size fails", v["other_ok_but_size_fails"], "| both fail", v["both_fail"])
    print("names led:", dict(leads))
    for name, by_method in sorted(per_name.items(), key=lambda kv: (kv[1]["tuned_v3"]["set"], kv[0])):
        v3 = by_method["tuned_v3"]
        print(v3["set"], name, v3["tasks"], "|", *[by_method[m]["passed"] for m in METHODS], "| size ok", *[by_method[m]["size_ok"] for m in METHODS], "| other ok", *[by_method[m]["other_ok"] for m in METHODS],
              "|", v3["most_common_size_m"], f"x{v3['written_that_way']}", "| ref", v3["reference"], "|", v3["failed_checks"])


if __name__ == "__main__":
    main()
