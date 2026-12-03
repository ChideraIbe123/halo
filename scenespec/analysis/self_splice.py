"""Report-only, CPU only, saved answers only: the self-splice. The object size an adapter writes at reduced strength
(the donor) is put into the scene the same adapter writes at full strength, rank for rank (variants.spliced). No
reference size is used to build any version; references are used only to score.

  splice, no chain   the spliced scene wherever both answers are readable, else the full-strength answer.
  splice with chain  the spliced scene if it passes the reference-free check (stage 1, stage 2 without the two
                     size-plausibility checks, stage 3); else the donor's answer as written if that passes; else
                     the full-strength answer.
With a names file, tasks whose object name is in it keep the full-strength answer. Tasks the donor file does not
hold keep the full-strength answer too.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.self_splice --run "label|full strength file|donor file|names file or -" [...] [--plain label=file ...] --out <result.json>
"""
import argparse
import collections
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.analysis.pooled_unseen import split
from scenespec.analysis.size_vote import reference_free
from scenespec.analysis.variants import DATA, score, spliced
from scenespec.geometry import Contract


def names_in(file):
    if file == "-":
        return set()
    text = Path(file).read_text()
    return set(json.loads(text)["names"]) if file.endswith(".json") else {json.loads(line)["object_name"] for line in text.splitlines() if line.strip()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs="+", required=True)
    ap.add_argument("--plain", nargs="*", default=[], help="label=answer file: scored as it is, for comparison (a pick file entry is given as label=file::key)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    by_id = {t["id"]: t for t in tasks}
    load = lambda file: {k: v["greedy"] for k, v in json.loads(Path(file).read_text())["outputs"].items()}      # noqa: E731
    contract = lambda t: Contract(object_name=t["object_name"], target_name=t["target_name"], **t["contract"])      # noqa: E731
    picks, steps, mains = {}, {}, {}
    for item in args.run:
        label, main_file, donor_file, names_file = item.split("|")
        main, donor, trained = load(main_file), load(donor_file), names_in(names_file)
        todo = [t for t in tasks if t["id"] in main and t["id"] in donor and t["object_name"] not in trained]
        proposal = {t["id"]: spliced(main[t["id"]], donor[t["id"]]) for t in todo}
        with ProcessPoolExecutor(10) as pool:
            ok = dict(pool.map(reference_free, [dict(id=t["id"], texts=[proposal[t["id"]] or "", donor[t["id"]]], contract=contract(t), menagerie=args.menagerie) for t in todo], chunksize=4))
        no_chain, chain, count = dict(main), dict(main), collections.Counter()
        for t in todo:
            key = t["id"]
            if proposal[key]:
                no_chain[key] = proposal[key]
            if ok[key][0]:
                chain[key], step = proposal[key], "1: donor size in the full-strength scene"
            elif ok[key][1]:
                chain[key], step = donor[key], "2: donor answer as written"
            else:
                step = "3: full-strength answer kept"
            count[step] += 1
        count["0: not touched (training name or no donor answer)"] = len(main) - len(todo)
        picks[f"{label}: full strength"], picks[f"{label}: donor as written"] = main, {**main, **{k: donor[k] for k in main if k in donor}}
        picks[f"{label}: splice, no chain"], picks[f"{label}: splice with chain"] = no_chain, chain
        steps[f"{label}: splice with chain"] = dict(sorted(count.items()))
        for v in ("donor as written", "splice, no chain", "splice with chain"):
            mains[f"{label}: {v}"] = f"{label}: full strength"
    for item in args.plain:
        label, file = item.split("=")
        path, _, key = file.partition("::")
        picks[label] = json.loads(Path(path).read_text())[key] if key else load(path)
    out = {}
    for label, chosen in picks.items():
        ids = [t["id"] for t in tasks if t["id"] in chosen]
        rows = score([by_id[k] for k in ids], {k: dict(greedy=chosen[k], sampled=[]) for k in ids}, sizes, args.menagerie)
        part = lambda test: [r for k, r in rows.items() if test(by_id[k], r)]      # noqa: E731,B023
        unseen = part(lambda t, r: r["group"] == "unseen_object")
        passed = lambda rs: sum(r["passed"] is True for r in rs)      # noqa: E731
        out[label] = dict(tasks=len(ids), passed=passed(rows.values()), dev_all=passed(part(lambda t, r: t["which"] == "dev")), dev_seen=passed(part(lambda t, r: t["which"] == "dev" and r["group"] == "seen_object")),
                          dev_unseen_object=passed(part(lambda t, r: t["which"] == "dev" and r["group"] == "unseen_object")), dev_unseen_pair=passed(part(lambda t, r: r["group"] == "unseen_pair")),
                          dev2=passed(part(lambda t, r: t["which"] == "dev2")), unseen_tasks=len(unseen), unseen_passed=passed(unseen), unseen_size_in_range=sum(split(r)[0] for r in unseen),
                          unseen_other_checks_pass=sum(split(r)[1] for r in unseen), chain_steps=steps.get(label), _rows={k: r["passed"] is True for k, r in rows.items()})
    for label, main in mains.items():
        a, b = out[label]["_rows"], out[main]["_rows"]
        helped, hurt = [k for k in a if a[k] and not b[k]], [k for k in a if not a[k] and b[k]]
        out[label]["against_full_strength"] = dict(help=len(helped), hurt=len(hurt), help_names=dict(collections.Counter(by_id[k]["object_name"] for k in helped).most_common()),
                                                   hurt_names=dict(collections.Counter(by_id[k]["object_name"] for k in hurt).most_common()))
    for entry in out.values():
        entry.pop("_rows")
    Path(args.out).write_text(json.dumps(dict(note="Report only. Saved greedy answers; real checker, stages 1 to 3, size tolerance 0.", runs=args.run, versions=out), indent=1) + "\n")
    Path(args.out).with_name(Path(args.out).stem + "_picks.json").write_text(json.dumps(picks) + "\n")
    for label, e in out.items():
        print(label, "|", {k: v for k, v in e.items() if k not in ("chain_steps", "against_full_strength")}, "|", e.get("chain_steps") or "", "|", e.get("against_full_strength") or "")


if __name__ == "__main__":
    main()
