"""Self-improvement rounds for the multi-object adapter. No human label and no teacher model inside the loop.

One round r (1 or 2): 4,000 new v1 tasks from a new seed (training-part names only, none matching a test set v1
item); the adapter of round r - 1 writes one answer per task; checker v1 keeps the answers that pass stages 1 to 3;
the kept answers join the training set and a new adapter is trained from the base model on everything.
Object size ranges in the loop's checker come from the size table only (scenespec/data/size_table_v1.json).

    python -m scenespec.multi.loop tasks --round 1
    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.multi.loop keep --round 1 --answers <outputs.json>
    python -m scenespec.multi.loop rows --round 1
"""
import argparse
import collections
import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.make_items import TARGET_WORDS
from scenespec.multi.make_items import training_pool, two_can_share
from scenespec.multi.prompt import build_prompt
from scenespec.multi.score import check, read
from scenespec.multi.sentences import clutter_sentence, parse_v1, two_sentence
from scenespec.size_lookup import load_chain, table_range
from scenespec.tasks.parse import head_noun

DATA, OUT = Path(__file__).parents[1] / "data", Path(__file__).parent / "data"
SEEDS, TASKS = {1: 20261210, 2: 20261211}, 4000


def table_sizes():
    """Size references of the loop's checker: every object range from the size table; target ranges as on file."""
    _, targets = load_chain()
    return dict(objects={name: table_range(entry) for name, entry in json.loads((DATA / "size_table_v1.json").read_text())["names"].items()}, targets=targets)


def signature(t):
    return (t["kind"], tuple(sorted(t["contract"]["objects"])), tuple(sorted(t["contract"]["task"])), t["target_name"], t["contract"]["relation"])


def step_tasks(args):
    sizes = table_sizes()
    train = training_pool(sizes["objects"], sizes["targets"])
    test = read(OUT / "test_multi_v1.jsonl")
    earlier = read(OUT / "sft_multi_v1_verified.jsonl") + [t for r in range(1, args.round) for t in read(OUT / f"loop_r{r}_tasks.jsonl")]
    texts, taken = {t["text"] for t in test + earlier}, {signature(t) for t in test}
    rng, items = random.Random(SEEDS[args.round]), []
    for kind in ("clutter", "two"):
        made = 0
        while made < TASKS // 2:
            names = rng.sample(sorted(train), 2 if kind == "two" else rng.choice((2, 3, 4)))
            task = names[:2] if kind == "two" else names[:1]
            listed = list(names)
            rng.shuffle(listed)
            if kind == "two":
                listed = list(task)
            slots = [s for s in train[task[0]] if all(s in train[t] for t in task) and s[0] not in {head_noun(x) for x in listed}]
            if kind == "two":
                slots = [s for s in slots if two_can_share(sizes["objects"][task[0]], sizes["objects"][task[1]], sizes["targets"][s[0]], s[1])]
            if not slots or len({head_noun(x) for x in listed}) != len(listed):
                continue
            target, relation = rng.choice(slots)
            phrase = f"{rng.choice(TARGET_WORDS)} {target}" if rng.random() < 0.5 else target
            text = clutter_sentence(rng, listed, task[0], phrase, relation) if kind == "clutter" else two_sentence(rng, task[0], task[1], phrase, relation)
            got = parse_v1(text)
            item = dict(id=f"loop{args.round}_{len(items):04d}", kind=kind, bucket="loop", text=text, contract=dict(objects=listed, task=task, target=got.get("target_phrase"), relation=relation), target_name=target)
            if not (got["ok"] and got["kind"] == kind and got["objects"] == listed and got["task"] == task and got["target"] == target and got["relation"] == relation) or text in texts or signature(item) in taken:
                continue
            texts.add(text)
            items.append(item)
            made += 1
    (OUT / f"loop_r{args.round}_tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in items))
    prompts = sorted((dict(id=t["id"], prompt=build_prompt(t["text"], t["contract"])) for t in items), key=lambda r: len(r["prompt"]))          # like lengths share a batch
    (OUT / f"loop_r{args.round}_prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in prompts))
    held = set(json.loads((DATA / "names_v12_split.json").read_text())["held_out"])
    print(json.dumps(dict(round=args.round, seed=SEEDS[args.round], tasks=len(items), by_kind=collections.Counter(t["kind"] for t in items), names=len({n for t in items for n in t["contract"]["objects"]}),
                          held_out_names=sum(n in held for t in items for n in t["contract"]["objects"]), sentences_shared_with_the_test_set=len({t["text"] for t in items} & {t["text"] for t in test}),
                          tasks_matching_a_test_item=sum(signature(t) in taken for t in items))))


def step_keep(args):
    items, answers, sizes = read(OUT / f"loop_r{args.round}_tasks.jsonl"), json.loads(Path(args.answers).read_text())["outputs"], table_sizes()
    text = lambda a: "" if a is None else a if isinstance(a, str) else a.get("greedy") or ""      # noqa: E731
    small = lambda t: dict(objects={n: sizes["objects"][n] for n in t["contract"]["objects"]}, targets={t["target_name"]: sizes["targets"][t["target_name"]]})      # noqa: E731
    with ProcessPoolExecutor(10) as pool:
        results = dict(pool.map(check, [(t, text(answers.get(t["id"])), small(t), args.menagerie, False) for t in items], chunksize=8))
    kept = [dict(id=t["id"], kind=t["kind"], text=t["text"], contract=t["contract"], target_name=t["target_name"], spec=json.loads(text(answers[t["id"]]))) for t in items if results[t["id"]]["passed"]]
    (OUT / f"loop_r{args.round}_kept.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    causes = collections.Counter(r["reason"].split(",")[0] for r in results.values() if not r["passed"])
    summary = dict(round=args.round, tasks=len(items), answered=sum(t["id"] in answers for t in items), kept=len(kept), kept_percent=round(100 * len(kept) / len(items), 1),
                   kept_by_kind={k: f'{sum(r["kind"] == k for r in kept)} of {sum(t["kind"] == k for t in items)}' for k in ("clutter", "two")}, first_failed_check=dict(causes.most_common(6)), answers=args.answers,
                   size_ranges="objects: the size table only; targets: the ranges on file for the target words")
    (OUT / f"loop_r{args.round}_kept_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


def step_rows(args):
    message = lambda role, content: dict(role=role, content=content, tool_calls=None)      # noqa: E731
    base = read(OUT / "sft_multi_v1.jsonl")
    kept = [r for k in range(1, args.round + 1) for r in read(OUT / f"loop_r{k}_kept.jsonl")]
    rows = base + [dict(prompt=[message("user", build_prompt(r["text"], r["contract"])), message("assistant", json.dumps(r["spec"]))], tools=None) for r in kept]
    out = "".join(json.dumps(r) + "\n" for r in rows)
    (OUT / f"sft_loop_r{args.round}.jsonl").write_text(out)
    print(json.dumps(dict(round=args.round, rows=len(rows), round_0_rows=len(base), kept_answers_added=len(kept), sha256=hashlib.sha256(out.encode()).hexdigest())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("tasks", "keep", "rows"))
    ap.add_argument("--round", type=int, required=True, choices=(1, 2))
    ap.add_argument("--answers")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    dict(tasks=step_tasks, keep=step_keep, rows=step_rows)[args.step](args)


if __name__ == "__main__":
    main()
