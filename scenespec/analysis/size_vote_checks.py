"""Report-only, CPU only, saved answers only: checks on version C of the size vote (scenespec/analysis/size_vote.py).

  swap      C with another teacher-taught adapter as the main model: it is the host, the second voter and the
            source of the training-name list. The other voters stay (few-shot prompt, v6b).
  ablation  C with two voters instead of three, for each pair: the voted size is the geometric mean of the two
            sorted sizes. The host is always v3u; the chain tries only models that voted, v3u first.
  third     C with another adapter as the self-taught voter (--third label=file).
  left      C's failing tasks among the 157 unseen-object tasks, by failed check, and whether any saved answer of
            any model or version has ever passed that task under today's checker and references.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.size_vote_checks --out scenespec/results/size_vote_checks_v0.json [--third v6b_seed1=scenespec/results/hf/n_dev.json]
"""
import argparse
import collections
import json
import os
from pathlib import Path

from scenespec.analysis.pooled_unseen import failed, split
from scenespec.analysis.size_vote import chain_picks
from scenespec.analysis.variants import DATA, RESULTS, report, score


def names_of(file):
    return {json.loads(line)["object_name"] for line in (DATA / file).read_text().splitlines() if line.strip()}


def every_saved_answer(ids):
    """{task id: set of answer texts} over every result file that holds model answers for these tasks."""
    texts = collections.defaultdict(set)
    for path in sorted(RESULTS.rglob("*.json")):
        try:
            data = json.loads(path.read_text())
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        outputs = data.get("outputs")
        if isinstance(outputs, dict):
            for key, entry in outputs.items():
                if key in ids and isinstance(entry, dict):
                    texts[key].update(t for t in [entry.get("greedy"), *(entry.get("sampled") or [])] if isinstance(t, str))
        for row in data.get("results", []) if isinstance(data.get("results"), list) else []:
            if isinstance(row, dict) and row.get("id") in ids and isinstance(row.get("output"), str):
                texts[row["id"]].add(row["output"])
        for value in data.values():          # pick files: {version: {task id: text}}
            if isinstance(value, dict):
                for key, text in value.items():
                    if key in ids and isinstance(text, str):
                        texts[key].add(text)
    return texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--third", nargs="*", default=[], help="label=answer file: C with this adapter as the self-taught voter")
    ap.add_argument("--skip_left", action="store_true")
    ap.add_argument("--answers", nargs="*", default=[], help="label=answer file[,answer file]: more saved answers; a file that lacks a task leaves the earlier file's answer")
    ap.add_argument("--config", nargs="*", default=[], help="'label|main|voter,voter,voter|host,host,host|names file': one more version; names file is a *_verified.jsonl or a {names: []} JSON")
    ap.add_argument("--only_extra", action="store_true", help="score only v3u, C and the versions given on the command line")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    sizes = json.loads((DATA / "sizes_v3_names_reviewed.json").read_text())
    tasks = [dict(json.loads(line), which="dev2" if "dev2" in file else "dev") for file in ("dev_v0.jsonl", "dev2_v0.jsonl") for line in (DATA / file).read_text().splitlines() if line.strip()]
    load = lambda *files: {k: v["greedy"] for f in files for k, v in json.loads(Path(f).read_text())["outputs"].items()}      # noqa: E731
    R = str(RESULTS) + "/"
    answer = dict(fewshot=load(R + "gemma_base_fewshot_dev_v0_outputs.json", R + "gemma_base_fewshot_v0_dev2_v0_outputs.json"), v3u=load(R + "hf/d_dev.json"), v6b=load(R + "hf/m_dev.json"),
                  v5=load(R + "hf/i_dev.json"), v5_seed1=load(R + "hf/k_dev.json"))
    trained = dict(v3u=names_of("sft_v3u_verified.jsonl"), v5=names_of("sft_v5_verified.jsonl"), v5_seed1=names_of("sft_v5_verified.jsonl"))
    configs = {"C": dict(main="v3u", voters=["fewshot", "v3u", "v6b"], hosts=["v3u", "v6b", "fewshot"]),
               "C, main v5": dict(main="v5", voters=["fewshot", "v5", "v6b"], hosts=["v5", "v6b", "fewshot"]),
               "C, main v5 seed 1": dict(main="v5_seed1", voters=["fewshot", "v5_seed1", "v6b"], hosts=["v5_seed1", "v6b", "fewshot"]),
               "C, voters few-shot + v3u": dict(main="v3u", voters=["fewshot", "v3u"], hosts=["v3u", "fewshot"]),
               "C, voters few-shot + v6b": dict(main="v3u", voters=["fewshot", "v6b"], hosts=["v3u", "v6b", "fewshot"]),
               "C, voters v3u + v6b": dict(main="v3u", voters=["v3u", "v6b"], hosts=["v3u", "v6b"])}
    if args.only_extra:
        configs = {"C": configs["C"]}
    for item in args.answers:
        label, files = item.split("=")
        answer[label] = load(*files.split(","))
        assert set(answer[label]) >= set(answer["v3u"]), label
    for item in args.config:
        label, main, voters, hosts, names = item.split("|")
        configs[label] = dict(main=main, voters=voters.split(","), hosts=hosts.split(","))
        trained[label] = set(json.loads(Path(names).read_text())["names"]) if names.endswith(".json") else {json.loads(line)["object_name"] for line in Path(names).read_text().splitlines() if line.strip()}
    for item in args.third:
        label, file = item.split("=")
        answer[label] = load(file)
        configs[f"C, third voter {label}"] = dict(main="v3u", voters=["fewshot", "v3u", label], hosts=["v3u", label, "fewshot"])
    picks, steps = {"v3u": answer["v3u"], "v5": answer["v5"], "v5 seed 1": answer["v5_seed1"], "v6b": answer["v6b"]}, {}
    if args.only_extra:
        picks = {"v3u": answer["v3u"], "v6b": answer["v6b"]}
    for label, c in configs.items():
        picks[label], steps[label] = chain_picks(tasks, answer, c["main"], c["voters"], c["hosts"], trained.get(label, trained.get(c["main"])), args.menagerie)
    for item in args.answers:
        picks[item.split("=")[0]] = answer[item.split("=")[0]]
    for item in args.third:
        picks[item.split("=")[0]] = answer[item.split("=")[0]]
    scored = {("greedy" if v == "v3u" else v): score(tasks, {k: dict(greedy=chosen[k], sampled=[]) for k in picks["v3u"]}, sizes, args.menagerie) for v, chosen in picks.items()}
    versions = report(scored, {v: [k for k in picks["v3u"] if picks[v][k] != picks["v3u"][k]] for v in picks if v != "v3u"}, tasks)
    versions["v3u"], scored["v3u"] = versions.pop("greedy"), scored.pop("greedy")
    by_id = {t["id"]: t for t in tasks}
    unseen = [t["id"] for t in tasks if scored["v3u"][t["id"]]["group"] == "unseen_object"]
    for v, rows in scored.items():
        pooled = [rows[k] for k in unseen]
        versions[v]["pooled_257"] = dict(passed=sum(r["passed"] is True for r in rows.values()), of=len(rows))
        versions[v]["pooled_unseen"]["counts"] = dict(tasks=len(pooled), passed=sum(r["passed"] is True for r in pooled), size_in_range=sum(split(r)[0] for r in pooled), other_checks_pass=sum(split(r)[1] for r in pooled))
        versions[v]["chain_steps"] = dict(sorted(steps.get(v, {}).items()))
    for v, main in [] if args.only_extra else (("C, main v5", "v5"), ("C, main v5 seed 1", "v5 seed 1")):          # each swap against its own main model
        helped = [k for k in scored[v] if scored[v][k]["passed"] and not scored[main][k]["passed"]]
        hurt = [k for k in scored[v] if not scored[v][k]["passed"] and scored[main][k]["passed"]]
        versions[v]["against_own_main"] = dict(main=main, help=len(helped), hurt=len(hurt), pooled_lead=versions[v]["pooled_257"]["passed"] - versions[main]["pooled_257"]["passed"],
                                               help_names=dict(collections.Counter(by_id[k]["object_name"] for k in helped).most_common()), hurt_names=dict(collections.Counter(by_id[k]["object_name"] for k in hurt).most_common()))
    out = dict(note="Report only. Saved greedy answers; real checker, stages 1 to 3, size tolerance 0; no reference size is used to build any version.", configs=configs, versions=versions)
    if not args.skip_left:
        texts = every_saved_answer(set(unseen))
        for label, chosen in picks.items():
            for key in unseen:
                texts[key].add(chosen[key])
        ever = score([by_id[k] for k in unseen], {k: dict(greedy="", sampled=sorted(texts[k])) for k in unseen}, sizes, args.menagerie, "best_of_k")
        left = [dict(id=k, set=by_id[k]["which"], name=by_id[k]["object_name"], target=by_id[k]["target_name"], text=by_id[k]["text"], failed=failed(scored["C"][k]), saved_answers=len(texts[k]),
                     any_saved_answer_passes=ever[k]["passed"] is True) for k in unseen if scored["C"][k]["passed"] is not True]
        out["left_in_C"] = dict(failing=len(left), never_passed_by_any_saved_answer=sum(not r["any_saved_answer_passes"] for r in left),
                                by_check={c: dict(tasks=n, never_passed=sum(c in r["failed"] and not r["any_saved_answer_passes"] for r in left),
                                                  names=dict(collections.Counter(r["name"] for r in left if c in r["failed"]).most_common()))
                                          for c, n in collections.Counter(c for r in left for c in r["failed"]).most_common()}, tasks=left)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    for v, e in versions.items():
        print(v, "| dev", " ".join(f"{g}={x['passed']}" for g, x in e["dev"].items()), "| dev2", e["dev2"]["all"]["passed"], "| 257:", e["pooled_257"]["passed"], "| unseen", e["pooled_unseen"]["counts"],
              "|", {k: x for k, x in e.get("against_greedy", {}).items() if k in ("help", "hurt")}, e.get("against_own_main", ""), e["chain_steps"])
    if "left_in_C" in out:
        print(json.dumps({k: v for k, v in out["left_in_C"].items() if k != "tasks"}, indent=1))
        for r in out["left_in_C"]["tasks"]:
            print(r["set"], r["name"], "|", r["target"], "|", ", ".join(r["failed"]), "| ever:", r["any_saved_answer_passes"], r["saved_answers"])


if __name__ == "__main__":
    main()
