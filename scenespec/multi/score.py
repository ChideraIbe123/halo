"""Score saved answers to v1 items with checker v1, and write the prompt files a model is asked with.

    python -m scenespec.multi.score prompts --items <items.jsonl> --mode plain|fewshot --out <prompts.jsonl>
    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.multi.score score --items <items.jsonl> --sizes <sizes.json> --answers <outputs.json> [--bootstrap_mujoco] [--stage4] [--out <results.json>]

Answers: {"outputs": {id: {"greedy": text}}} (scenespec/infer_plain.py --prompts) or {"outputs": {id: text}}. One greedy
answer per item; `passed` is stages 1 to 3; stage 4 is reported apart.
"""
import argparse
import collections
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.bootstrap import bootstrap_menagerie, bootstrap_mujoco
from scenespec.multi.geometry import ContractV1
from scenespec.multi.prompt import build_fewshot_prompt, build_prompt

FEWSHOT = Path(__file__).parent / "data" / "fewshot_multi_v1.jsonl"


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def check(job):
    import importlib      # noqa: PLC0415 - mujoco is needed only here

    sim, checker = importlib.import_module("scenespec.multi.sim"), importlib.import_module("scenespec.multi.checker")
    item, text, sizes, menagerie, stage4 = job
    c = item["contract"]
    contract = ContractV1(objects=tuple((n, n) for n in c["objects"]), task=tuple(c["task"]), target=c["target"], relation=c["relation"], target_name=item["target_name"])
    report = checker.check_output(text, contract, sizes, sim=lambda spec, relation: sim.check_sim(spec, relation, Path(menagerie)),
                                  controller=(lambda spec, relation: sim.check_controller(spec, relation, Path(menagerie))) if stage4 else None)
    return item["id"], {k: report[k] for k in ("stage1", "stage2", "stage3", "stage4", "passed", "reason")} | dict(stage4_checks=report.get("stage4_checks"))


def score(items, answers, sizes, menagerie, stage4=False):
    text = lambda a: a if isinstance(a, str) or a is None else a.get("greedy")      # noqa: E731
    jobs = [(t, text(answers.get(t["id"])) or "", sizes, menagerie, stage4) for t in items]
    with ProcessPoolExecutor(10) as pool:
        results = dict(pool.map(check, jobs, chunksize=4))
    cells = collections.defaultdict(lambda: collections.Counter())
    for t in items:
        r = results[t["id"]]
        for cell in ("all", t["kind"], t["bucket"], f'{t["bucket"]}, {t["kind"]}'):
            cells[cell].update(items=1, stage1=r["stage1"] is True, stage2=r["stage2"] is True, passed=r["passed"] is True, stage4_ran=r["stage4"] is not None, stage4=r["stage4"] is True)
    causes = collections.Counter(r["reason"].split(",")[0] for r in results.values() if not r["passed"])
    return dict(by_cell={k: dict(v) for k, v in cells.items()}, first_failed_check=dict(causes.most_common())), results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("prompts", "score"))
    ap.add_argument("--items", required=True)
    ap.add_argument("--mode", choices=("plain", "fewshot"), default="plain")
    ap.add_argument("--sizes")
    ap.add_argument("--answers")
    ap.add_argument("--stage4", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    ap.add_argument("--bootstrap_mujoco", action="store_true", help="fetch the pinned MuJoCo wheels and Menagerie models into a temp folder, as the eval command does")
    args = ap.parse_args()
    if args.step == "score" and args.bootstrap_mujoco and not args.menagerie:
        folder = tempfile.mkdtemp(prefix="scenespec_")
        bootstrap_mujoco(folder)
        args.menagerie = bootstrap_menagerie(folder)["root"]
    items = read(args.items)
    if args.step == "prompts":
        examples = read(FEWSHOT) if args.mode == "fewshot" else None
        rows = [dict(id=t["id"], prompt=build_fewshot_prompt(t["text"], t["contract"], examples) if examples else build_prompt(t["text"], t["contract"])) for t in items]
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps(dict(prompts=len(rows), mode=args.mode, longest_characters=max(len(r["prompt"]) for r in rows))))
        return
    summary, results = score(items, json.loads(Path(args.answers).read_text())["outputs"], json.loads(Path(args.sizes).read_text()), args.menagerie, args.stage4)
    print(json.dumps(summary))
    if args.out:
        Path(args.out).write_text(json.dumps(dict(answers=args.answers, summary=summary, results=results), indent=1) + "\n")


if __name__ == "__main__":
    main()
