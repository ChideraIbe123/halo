"""Held-out set v1, steps 4 to 6: targets, task sentences, the split into set A and set B, and the review file.
Only `targets` is paid (OpenAI, cached outside the repo). Nothing is scored here and no model answers a task.

  targets  for each kept name the frontier model picks, from the training target list, two containers and two
           surfaces where a person would plausibly put that object. One name per call.
  tasks    four sentences per name in DROID style: a real training sentence with that target and relation, with
           the name's wording swapped in for the object phrase. A sentence is kept only if the task parser reads
           it with that object, target and relation; a donor whose sentence, with the object blanked, equals a
           dev, dev2 or test sentence is not used (eval files are read as text only). When no donor works the
           plain forms "put the X in the Y" / "put the X on the Y" are used.
  split    kept names that have four tasks, sorted, shuffled with random.Random(20261204); the first half is
           set A and the second half set B. With an odd count the last name goes to neither.
  review   one CSV row per drawn name: definition, the five ranges, the proposed range, evidence links, the
           sentences, and empty correction columns.

    python -m scenespec.tasks.build_heldout_v1 targets --cache ~/Documents/Halo-Competition/heldout_v1/targets.jsonl --cap 25
    python -m scenespec.tasks.build_heldout_v1 tasks --cache ~/Documents/Halo-Competition/heldout_v1/targets.jsonl
    python -m scenespec.tasks.build_heldout_v1 split
    python -m scenespec.tasks.build_heldout_v1 review [--evidence scenespec/data/heldout_v1_evidence.json]
"""
import argparse
import collections
import csv
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scenespec.analysis.overlap_audit import blank
from scenespec.geometry import GRIPPER_MAX_WIDTH_M
from scenespec.tasks.build_swaps import can_hold, order
from scenespec.tasks.parse import parse
from scenespec.teacher.paid import OverCap, chat

DATA = Path(__file__).parents[1] / "data"
MODEL, EFFORT, BUDGET, SEED = "gpt-6.2-astra", "xhigh", "heldout_v1", 20261204
PROMPT = """Object: {phrase}
Meaning: {definition}

A person at home or at work is tidying a table. From the two lists below, pick the two containers this object would most plausibly be put IN, and the two surfaces it would most plausibly be put ON. Use only names from the lists, spelled as given, and pick four different names.

Containers: {containers}
Surfaces: {surfaces}

Answer with one JSON object: {{"containers": ["...", "..."], "surfaces": ["...", "..."]}}"""
PLAIN = {"in": "put the {object} in the {target}", "on": "put the {object} on the {target}"}


def kept_names():
    names = {c["name"]: c for c in json.loads((DATA / "heldout_v1_names.json").read_text())["names"]}
    return [dict(names[r["name"]], proposed_cm=r["proposed_cm"]) for r in json.loads((DATA / "heldout_v1_estimates.json").read_text())["names"] if r["kept"]]


def donors_by_slot():
    """{(target name, relation): usable training sentences}, and the two target lists."""
    targets = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["targets"]
    eval_tasks = [json.loads(line) for file in ("dev_v0.jsonl", "dev2_v0.jsonl", "test_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]      # text and names only
    eval_blanks = {blank(t) for t in eval_tasks} - {None}
    slots = collections.defaultdict(list)
    for line in (DATA / "train_v1.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["target_name"] in targets and blank(d) not in eval_blanks and d["text"].count(d["contract"]["object"]) == 1:
            slots[(d["target_name"], d["contract"]["relation"])].append(d)
    return slots, sorted({t for t, r in slots if r == "in"}), sorted({t for t, r in slots if r == "on"})


def picks(cache):
    done = {}
    if Path(cache).exists():
        for line in Path(cache).read_text().splitlines():
            row = json.loads(line)
            done[row["name"]] = row
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("targets", "tasks", "split", "review"))
    ap.add_argument("--cache", default="")
    ap.add_argument("--cap", type=float, default=0.0)
    ap.add_argument("--evidence", default="")
    args = ap.parse_args()
    if args.step == "targets":
        slots, containers, surfaces = donors_by_slot()
        cache, done, lock = Path(args.cache).expanduser(), picks(Path(args.cache).expanduser()), threading.Lock()

        def one(c):
            if c["name"] in done:
                return
            try:
                text, usd = chat(MODEL, PROMPT.format(phrase=c["phrase"], definition=c["definition"], containers=", ".join(containers), surfaces=", ".join(surfaces)), BUDGET, args.cap, max_tokens=32000, effort=EFFORT)
                answer = json.loads(text)
                row = dict(name=c["name"], containers=[str(v) for v in answer["containers"]], surfaces=[str(v) for v in answer["surfaces"]], usd=round(usd, 5))
            except OverCap as error:
                print("cap:", error, flush=True)
                return
            except (RuntimeError, ValueError, KeyError, TypeError) as error:
                print("failed:", c["name"], str(error)[:160], flush=True)
                return
            with lock:
                done[c["name"]] = row
                with cache.open("a") as f:
                    f.write(json.dumps(row) + "\n")

        names = kept_names()
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(one, names))
        print(json.dumps(dict(names=len(names), answered=sum(c["name"] in done for c in names), usd=round(sum(done[c["name"]]["usd"] for c in names if c["name"] in done), 2))))
    elif args.step == "tasks":
        slots, containers, surfaces = donors_by_slot()
        targets, done = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())["targets"], picks(Path(args.cache).expanduser())
        out, stats = [], collections.Counter()
        for c in kept_names():
            pick = done.get(c["name"])
            if not pick:
                stats["names with no target answer"] += 1
                continue
            wanted = [(t, "in") for t in pick["containers"] if t in containers][:2] + [(t, "on") for t in pick["surfaces"] if t in surfaces][:2]
            made = []
            for target, relation in wanted:
                sentence = None
                for d in sorted(slots[(target, relation)], key=lambda d: order(c["name"] + d["id"])):
                    text = d["text"].replace(d["contract"]["object"], c["wording"])
                    read = parse(text)
                    if read.ok and read.object == c["name"] and read.target == target and read.relation == relation and text not in {m["text"] for m in made}:
                        sentence = dict(text=text, contract=dict(object=read.object_phrase, target=read.target_phrase, relation=relation), swapped_from=d["id"])
                        break
                if sentence is None:
                    text = PLAIN[relation].format(object=c["wording"], target=target)
                    read = parse(text)
                    if read.ok and read.object == c["name"] and read.target == target and read.relation == relation:
                        sentence, stats["plain form used"] = dict(text=text, contract=dict(object=read.object_phrase, target=read.target_phrase, relation=relation), swapped_from=None), stats["plain form used"] + 1
                if sentence:
                    low = [v[0] / 100 for v in c["proposed_cm"]]
                    made.append(dict(**sentence, object_name=c["name"], target_name=target, synthetic=True, bucket="eval_unseen_object", target_kind="container" if relation == "in" else "surface",
                                     fits_by_proposed_range=bool(can_hold(dict(low=low), targets[target], relation))))
            stats[f"names with {len(made)} tasks"] += 1
            out += [dict(id=f"heldout_v1_{c['name'].replace(' ', '_')}_{k:02d}", **task) for k, task in enumerate(made)]
        (DATA / "heldout_v1_tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in out))
        print(json.dumps(dict(tasks=len(out), does_not_fit_by_proposed_range=sum(not t["fits_by_proposed_range"] for t in out), targets=len({t["target_name"] for t in out}), **stats)))
    elif args.step == "split":
        tasks = [json.loads(line) for line in (DATA / "heldout_v1_tasks.jsonl").read_text().splitlines()]
        count = collections.Counter(t["object_name"] for t in tasks)
        names = sorted(n for n, k in count.items() if k == 4)
        random.Random(SEED).shuffle(names)
        half = len(names) // 2
        sets = dict(a=sorted(names[:half]), b=sorted(names[half: 2 * half]))
        for key, members in sets.items():
            (DATA / f"heldout_v1_set_{key}.jsonl").write_text("".join(json.dumps(dict(t, set=key.upper())) + "\n" for t in tasks if t["object_name"] in members))
        (DATA / "heldout_v1_split.json").write_text(json.dumps(dict(name="heldout_v1_split", seed=SEED, rule="scenespec/tasks/build_heldout_v1.py split",
                                                                    note="Set A is for decisions. Set B is sealed and scored once, at the end, with the test set. Nothing is scored before the participant approves the references.",
                                                                    set_a=sets["a"], set_b=sets["b"], in_neither=sorted(set(count) - set(sets["a"]) - set(sets["b"]))), indent=1) + "\n")
        print(json.dumps(dict(names_with_four_tasks=len(names), set_a=len(sets["a"]), set_b=len(sets["b"]), tasks_per_set=4 * half)))
    else:
        drawn = json.loads((DATA / "heldout_v1_names.json").read_text())["names"]
        estimates = {r["name"]: r for r in json.loads((DATA / "heldout_v1_estimates.json").read_text())["names"]}
        earlier = {c["name"]: c for c in json.loads((DATA / "name_pool_v5_trimmed.json").read_text())["names"]}
        evidence = {r["name"]: r for r in json.loads(Path(args.evidence).read_text())["names"]} if args.evidence else {}
        tasks, split = collections.defaultdict(list), {}
        if (DATA / "heldout_v1_tasks.jsonl").exists():
            for line in (DATA / "heldout_v1_tasks.jsonl").read_text().splitlines():
                tasks[json.loads(line)["object_name"]].append(json.loads(line)["text"])
        if (DATA / "heldout_v1_split.json").exists():
            saved = json.loads((DATA / "heldout_v1_split.json").read_text())
            split = {**{n: "A" for n in saved["set_a"]}, **{n: "B" for n in saved["set_b"]}}
        span = lambda v: f"{v[0]:g} to {v[1]:g}"      # noqa: E731
        with open(DATA / "heldout_v1_review.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["name", "phrase", "source", "definition", "earlier_pool_frequency_rank", "earlier_pool_everyday_item", "earlier_pool_weapon", "set",
                             *[f"estimate_{k}_cm (smallest | middle | largest)" for k in range(1, 6)], "reasons", "estimates_agreeing", "kept_by_agreement", "prop_smallest_cm", "prop_middle_cm", "prop_largest_cm",
                             "prop_gripper_rule", "sentence_1", "sentence_2", "sentence_3", "sentence_4", "pages_accepted", "page_links", "page_sizes_cm", "page_items", "quotes", "partial_pages (one or two sizes)", "pages_rejected",
                             "corr_keep", "corr_smallest_cm", "corr_middle_cm", "corr_largest_cm", "corr_gripper_rule", "corr_note"])
            for c in drawn:
                r, e, old = estimates.get(c["name"], {}), evidence.get(c["name"], {}), earlier.get(c["name"], {})
                ranges = [" | ".join(span(v) for v in est) for est in r.get("estimates_cm", [])] + [""] * 5
                prop = [span(v) for v in r["proposed_cm"]] if r.get("kept") else ["", "", ""]
                rule = ("supported" if r["proposed_cm"][1][0] / 100 <= GRIPPER_MAX_WIDTH_M else "unsupported") if r.get("kept") else ""
                accepted = e.get("accepted", [])
                writer.writerow([c["name"], c["phrase"], c["source"], c["definition"], old.get("frequency_rank", ""), old.get("everyday_item", ""), old.get("weapon", ""), split.get(c["name"], ""),
                                 *ranges[:5], " || ".join(r.get("reasons", [])), len(r["agreeing"]) if r.get("agreeing") else 0, "yes" if r.get("kept") else "no", *prop, rule, *(tasks[c["name"]] + [""] * 4)[:4],
                                 len(accepted), " | ".join(x["url"] for x in accepted), " | ".join(" x ".join(span(v) for v in x["extents_cm"]) for x in accepted), " | ".join(str(x["item"]) for x in accepted),
                                 " | ".join("; ".join(x["quotes"]) for x in accepted),
                                 " | ".join(f"{x['url']} [{x['item']}]: " + ", ".join(f"{k} {span(v['cm'])} cm (\"{v['quote']}\")" for k, v in x["sizes"].items()) for x in e.get("partial", [])),
                                 " | ".join(f"{x['url']} ({x['reason']})" for x in e.get("rejected", [])), "", "", "", "", "", ""])
        print(json.dumps(dict(rows=len(drawn), kept_by_agreement=sum(bool(estimates.get(c["name"], {}).get("kept")) for c in drawn), with_evidence=sum(bool(evidence.get(c["name"], {}).get("accepted")) for c in drawn))))


if __name__ == "__main__":
    main()
