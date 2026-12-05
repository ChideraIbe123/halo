"""Report only, CPU only, saved answers only (DECISIONS.md, 2026-12-05): the donors of the donor vote one by one, the
direction of their size errors, the vote over every subset of the four donors, the variant that asks the thinking
donor only when the fast donors disagree, and the time split of the eval command. Dev is the eval command's own run;
set A is the saved-answer job. Set B, the test set and the fresh set are never read. No size reference is used to
build any version; references are used to score.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.donor_report --out scenespec/results/donor_report_v0.json
"""
import argparse
import collections
import itertools
import json
import math
import os
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.size_vote import reference_free
from scenespec.analysis.variants import DATA, RESULTS, score
from scenespec.geometry import SIZE_TOLERANCE, Contract, _in_range
from scenespec.prompt import read_size_line
from scenespec.spec import SpecError, parse_spec
from scenespec.vote import put_in, vote

SETS = {"dev": ("dev_v0_plus_dev2_v0.jsonl", "sizes_v3_names_reviewed.json", "modal/m_dev_dv.json"), "set A": ("heldout_v2_set_a.jsonl", "sizes_heldout_v2.json", "modal/m_a_s0.json")}
EXPECTED = {"dev": dict(alone=194, vote=213), "set A": dict(alone=147, vote=157)}
VOTERS = ("fewshot", "half", "direct", "think")
FAST = ("fewshot", "half", "direct")
DONORS = ("full",) + VOTERS
WORDS = dict(full="adapter at 1.0", half="adapter at 0.5", fewshot="few-shot", direct="direct question", think="thinking question", voted="median of the four")
BINS = ((0, 5, "under 5 cm"), (5, 10, "5 to 10 cm"), (10, 20, "10 to 20 cm"), (20, 1e9, "over 20 cm"))
EXTENTS = ("smallest", "middle", "largest")
DISAGREE = 1.5
TEST = dict(tasks=300, unseen=169)


def scene_size(text):
    try:
        return sorted(parse_spec(text or "").object.size_m)
    except SpecError:
        return None


def disagree(sizes):
    """The fast donors disagree: fewer than two finished, or on some rank the largest is over 1.5 times the smallest."""
    got = [s for s in sizes if s]
    return len(got) < 2 or any(max(s[k] for s in got) > DISAGREE * min(s[k] for s in got) for k in range(3))


def errors(size, ref):
    """[(extent, "small" | "big", ratio to the nearest range end)] for the extents outside the tolerance range."""
    out = []
    for k, (v, lo, hi) in enumerate(zip(size, ref["low"], ref["high"])):
        if lo is not None and v < lo * (1 - SIZE_TOLERANCE):
            out.append((EXTENTS[k], "small", lo / v))
        elif hi is not None and v > hi * (1 + SIZE_TOLERANCE):
            out.append((EXTENTS[k], "big", v / hi))
    return out


def one_set(label, menagerie):
    task_file, size_file, answer_file = SETS[label]
    tasks = [json.loads(line) for line in (DATA / task_file).read_text().splitlines() if line.strip()]
    sizes = json.loads((DATA / size_file).read_text())
    saved = json.loads((RESULTS / answer_file).read_text())
    answers = saved["outputs"]
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    main = {t["id"]: answers[t["id"]]["greedy"] for t in tasks}
    todo = [t for t in tasks if t["object_name"] not in trained and "donor" in answers[t["id"]] and "size_direct" in answers[t["id"]]]
    by_id = {t["id"]: t for t in tasks}
    half = {t["id"]: answers[t["id"]]["donor"] for t in todo}
    donor = {t["id"]: dict(full=scene_size(main[t["id"]]), half=scene_size(half[t["id"]]), fewshot=scene_size(answers[t["id"]].get("fewshot")),
                           direct=read_size_line(answers[t["id"]]["size_direct"]), think=read_size_line(answers[t["id"]]["size_think"])) for t in todo}
    ref = lambda key: sizes["objects"].get(by_id[key]["object_name"])      # noqa: E731
    in_range = lambda key, size: bool(size and ref(key)) and all(_in_range(v, lo, hi) for v, lo, hi in zip(size, ref(key)["low"], ref(key)["high"]))      # noqa: E731
    # 1. each donor alone
    voted4 = {k: vote([donor[k][d] for d in VOTERS]) for k in donor}
    alone = {WORDS[d]: dict(tasks=len(donor), finished=sum(donor[k][d] is not None for k in donor), size_in_range=sum(in_range(k, donor[k][d]) for k in donor)) for d in DONORS}
    alone[WORDS["voted"]] = dict(tasks=len(donor), finished=sum(v is not None for v in voted4.values()), size_in_range=sum(in_range(k, v) for k, v in voted4.items()))
    any_in = dict(at_least_one_of_the_five_donors_in_range=sum(any(in_range(k, donor[k][d]) for d in DONORS) for k in donor),
                  at_least_one_of_the_four_voting_donors_in_range=sum(any(in_range(k, donor[k][d]) for d in VOTERS) for k in donor),
                  how_many_of_the_four_in_range=dict(sorted(collections.Counter(sum(in_range(k, donor[k][d]) for d in VOTERS) for k in donor).items())))
    # 2. direction of the errors by the real size of the object
    which_bin = lambda key: next(name for lo, hi, name in BINS if lo <= 100 * (ref(key)["low"][2] + ref(key)["high"][2]) / 2 < hi)      # noqa: E731
    direction = {}
    for d in DONORS + ("voted",):
        rows = {}
        for name in [b[2] for b in BINS] + ["all"]:
            keys = [k for k in donor if ref(k) and (name == "all" or which_bin(k) == name)]
            size_of = lambda k: voted4[k] if d == "voted" else donor[k][d]      # noqa: E731,B023
            found = {k: errors(size_of(k), ref(k)) for k in keys if size_of(k)}
            out = {k: e for k, e in found.items() if e}
            flat = [e for es in out.values() for e in es]
            ratio = lambda side: round(statistics.median([r for _, s, r in flat if s == side]), 2) if any(s == side for _, s, _ in flat) else None      # noqa: E731,B023
            rows[name] = dict(tasks=len(keys), finished=len(found), out_of_range=len(out), some_extent_too_small=sum(any(s == "small" for _, s, _ in es) for es in out.values()),
                              some_extent_too_big=sum(any(s == "big" for _, s, _ in es) for es in out.values()),
                              by_extent={ext: dict(too_small=sum(e == ext and s == "small" for e, s, _ in flat), too_big=sum(e == ext and s == "big" for e, s, _ in flat)) for ext in EXTENTS},
                              median_ratio_too_small=ratio("small"), median_ratio_too_big=ratio("big"))
        direction[WORDS[d]] = rows
    # 3 and 4. the vote over every subset, and the variant
    subsets = [c for n in range(1, 5) for c in itertools.combinations(VOTERS, n)]
    needs_think = {k: disagree([donor[k][d] for d in FAST]) for k in donor}
    voted = {(k, s): vote([donor[k][d] for d in s]) for k in donor for s in subsets}
    for k in donor:
        voted[k, "variant"] = vote([donor[k][d] for d in (VOTERS if needs_think[k] else FAST)])
    labels = subsets + ["variant"]
    proposal = {key: put_in(main[key[0]], v) if v else None for key, v in voted.items()}
    texts = {k: sorted({p for (key, _), p in proposal.items() if key == k and p} | {half[k]}) for k in donor}
    contract = lambda t: Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"])      # noqa: E731
    with ProcessPoolExecutor(10) as pool:
        ok = {key: dict(zip(texts[key], flags)) for key, flags in pool.map(reference_free, [dict(id=t["id"], texts=texts[t["id"]], contract=contract(t), menagerie=menagerie) for t in todo], chunksize=4)}
    versions = {}

    def record(name, chosen, steps=None, size=None):
        rows = score(tasks, {k: dict(greedy=v, sampled=[]) for k, v in chosen.items()}, sizes, menagerie)
        unseen = [rows[k] for k in donor]
        versions[name] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows), passed_on_unseen_name_tasks=sum(r["passed"] is True for r in unseen), unseen_name_tasks=len(unseen),
                              final_size_in_range=sum(split(r)[0] for r in unseen), other_checks_pass=sum(split(r)[1] for r in unseen), voted_size_in_range=size, chain_steps=steps)

    record("adapter alone", main)
    for s in labels:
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
        name = "thinking only when the fast donors disagree" if s == "variant" else " + ".join(WORDS[d] for d in s)
        record(name, chosen, dict(sorted(count.items())), sum(in_range(k, voted[k, s]) for k in donor))
    four = " + ".join(WORDS[d] for d in VOTERS)
    check = dict(alone=versions["adapter alone"]["passed"], vote=versions[four]["passed"], expected=EXPECTED[label])
    assert check["alone"] == EXPECTED[label]["alone"] and check["vote"] == EXPECTED[label]["vote"], check
    variant = dict(tasks=len(donor), thinking_needed=sum(needs_think.values()), share=round(sum(needs_think.values()) / len(donor), 3), thinking_finished_where_needed=sum(donor[k]["think"] is not None for k in donor if needs_think[k]),
                   **{k: versions["thinking only when the fast donors disagree"][k] for k in ("passed", "of", "final_size_in_range", "voted_size_in_range")})
    return dict(tasks=len(tasks), unseen_name_tasks=len(donor), sanity=check, donors_alone=alone, coverage=any_in, error_direction=direction, versions=versions, variant=variant, seconds=saved.get("seconds"))


def timing(dev, set_a):
    """The eval command's time by step at test size, scaled per task from the dev run, and one run of each variant."""
    d, a = dev["seconds"], set_a["seconds"]
    n, u = dev["tasks"], dev["unseen_name_tasks"]
    per_task = {"dev run": dict(answers=d["answers"] / n, half=d["self_splice_donor"] / u, fewshot=d["donor_vote_fewshot"] / u, direct=d["donor_vote_direct"] / u, think=d["donor_vote_think"] / u),
                "set A run": dict(answers=a["answers"] / set_a["tasks"], half=a["self_splice_donor"] / set_a["unseen_name_tasks"], fewshot=a["donor_vote_fewshot"] / set_a["unseen_name_tasks"],
                                  direct=a["donor_vote_direct"] / set_a["unseen_name_tasks"], think=a["donor_vote_think"] / set_a["unseen_name_tasks"])}
    checks = sum(v for k, v in d.items() if k.startswith("score_") or k.endswith("_check"))
    r = per_task["dev run"]
    step = dict(load=d["load"], answers=r["answers"] * TEST["tasks"], half=r["half"] * TEST["unseen"], fewshot=r["fewshot"] * TEST["unseen"], direct=r["direct"] * TEST["unseen"], think=r["think"] * TEST["unseen"],
                scoring_and_checks=checks * TEST["tasks"] / n, bootstrap_and_start=12.0)
    think_low = per_task["set A run"]["think"] * TEST["unseen"]
    batch = dict(dev=d["donor_vote_think"] / math.ceil(u / 32), set_a=a["donor_vote_think"] / math.ceil(set_a["unseen_name_tasks"] / 32))
    fixed = step["load"] + step["answers"] + step["half"] + step["scoring_and_checks"] + step["bootstrap_and_start"]          # the 0.5 pass stays: the chain's second step uses it
    runs = {}
    for s in [c for k in range(1, 5) for c in itertools.combinations(VOTERS, k)]:
        base = fixed + sum(step[x] for x in s if x in ("fewshot", "direct"))
        low, high = (base + think_low, base + step["think"]) if "think" in s else (base, base)
        runs[" + ".join(WORDS[x] for x in s)] = dict(minutes_low=round(low / 60, 1), minutes_high=round(high / 60, 1), within_25_minutes=high <= 1500)
    share = max(dev["variant"]["share"], set_a["variant"]["share"])
    batches = math.ceil(share * TEST["unseen"] / 32)
    base = fixed + step["fewshot"] + step["direct"]
    low, high = base + batches * batch["set_a"], base + batches * batch["dev"]
    runs["thinking only when the fast donors disagree"] = dict(minutes_low=round(low / 60, 1), minutes_high=round(high / 60, 1), within_25_minutes=high <= 1500, thinking_share_used=share, thinking_batches_of_32=batches)
    return dict(note="Seconds. Test size: 300 tasks, 169 with a name outside the training list. Per-task rates from the dev run of the eval command (257 tasks, 157 unseen); the thinking step is given at the dev rate (high) and the set A rate (low). "
                     "Bootstrap and start: the dev job's wall time minus its timed steps. The 0.5 pass is kept in every variant because the chain's second step uses it. The variant's thinking time: batches of 32 needed for the larger "
                     "of the two measured shares, at the measured seconds per thinking batch of set A (low) and dev (high).",
                seconds_per_task=per_task, seconds_per_thinking_batch_of_32=batch, test_size_steps={k: round(v, 1) for k, v in step.items()}, test_size_total_minutes=round(sum(step.values()) / 60, 1),
                test_size_total_minutes_with_set_a_thinking_rate=round((sum(step.values()) - step["think"] + think_low) / 60, 1), one_run_by_variant=runs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    out = {label: one_set(label, args.menagerie) for label in SETS}
    out["eval_time"] = timing(out["dev"], out["set A"])
    out["note"] = "Report only. Saved greedy answers; real checker, stages 1 to 3. Dev: the eval command's own run. Set A: the saved-answer job."
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for label in SETS:
        print(label, json.dumps(out[label]["sanity"]), json.dumps(out[label]["coverage"]), json.dumps(out[label]["variant"]))
        for name, v in out[label]["donors_alone"].items():
            print("  alone |", name, v)
        for name, v in out[label]["versions"].items():
            print("  vote  |", name, v["passed"], v["voted_size_in_range"], v["final_size_in_range"], v["chain_steps"])
    print(json.dumps(out["eval_time"], indent=1))


if __name__ == "__main__":
    main()
