"""Breadth: many different tasks, one scene each, every scene written by the tuned Gemma model.

The planner writes the task sentences a pick-and-place policy should be able to do, grouped by what makes each one
easy or hard. The model writes a scene for every sentence, the scenes run as written, and the report says which
kinds of task a policy can do. The per-task suite (`build`) asks the other question: under which conditions one
task breaks.
"""

import collections
import json

import numpy as np

from scenesuite import regions, runs
from scenesuite.features import FEATURES, from_spec
from scenesuite.llm import ask
from scenesuite.objects import size_class
from scenesuite.plan import PLANNER, read_plan
from scenesuite.tasks import load_sizes
from scenesuite.verdict import wilson

STEPS = {
    "path_reachable": "could not reach the object",
    "object_lifted": "never lifted the object",
    "object_carried": "lifted it, lost it on the way",
    "goal_reached": "carried it, missed the target",
    "object_released": "reached the target, did not let go",
    "object_at_rest": "let go, object still moving",
}
GROUPS = (
    "everyday and easy to grip",
    "small",
    "thin or flat",
    "long",
    "bulky or wide",
    "tall or tippy",
    "soft or odd-shaped",
    "tight fit into the target",
)
PROMPT = """A robot arm with a parallel gripper works at a table. A policy for it was trained to pick up one object and put it in or on one target. We want to know which tasks it can do, so write a broad set of task sentences it should be able to do.

Write {n} different task sentences. Rules code enforces:
- Each sentence has exactly one of these two forms: "put the <object> in the <target>" or "put the <object> on the <target>". You may add a colour or material before the object or the target ("put the red marker in the metal cup"). Nothing else: no second object, no location clause.
- The target's last word must be one of: {targets}. Use "in" with something that holds things and "on" with something flat.
- The object is one rigid everyday thing a hand could pick up, small enough for a gripper that opens 8.5 cm. No liquids, no living things, nothing that is itself a target.
- No two sentences use the same object word.

Spread the sentences over these groups, about equally, by what the OBJECT is like for a gripper: {groups}. Within each group vary the kind of place it comes from (kitchen, workshop, office, bathroom, toys, food, garden) and use both "in" and "on" tasks.

Answer with one JSON object and nothing else: {{"tasks": [{{"sentence": "put the ... in the ...", "group": "<one of the groups, exactly>", "place": "kitchen"}}, ...]}}"""


def ask_tasks(n, cache_dir, ledger, cap_dollars, model=PLANNER):
    """The planner's task sentences: (tasks kept, what the call cost). Duplicated objects and unknown groups go."""
    targets = sorted(load_sizes()["targets"])
    reply = ask(
        [{"role": "user", "content": PROMPT.format(n=n, targets=", ".join(targets), groups="; ".join(GROUPS))}],
        cache_dir=str(cache_dir),
        ledger=str(ledger),
        cap_dollars=cap_dollars,
        model=model,
    )
    seen, kept = set(), []
    for t in read_plan(reply["text"]).get("tasks", []):
        sentence = str(t.get("sentence", "")).strip().lower()
        if sentence and sentence not in seen and t.get("group") in GROUPS:
            seen.add(sentence)
            kept.append(dict(sentence=sentence, group=t["group"], place=str(t.get("place", ""))))
    return kept, dict(model=model, seconds=reply["seconds"], dollars=reply["dollars"], asked=n, kept=len(kept))


def rate(wins, n):
    return dict(n=n, percent=round(100 * wins / n, 1) if n else None, interval=wilson(wins, n))


def report(key, tag, policies=None):
    """Which tasks a policy can do: by the planner's group, by relation and by the object's size class, over the
    scenes the scripted controller solves, with the share of sentences that gave a usable scene at all."""
    folder = runs.run_dir(key)
    planned = {t["sentence"]: t for t in runs.read_json(folder / "tasks.json")["tasks"]}
    live = runs.read_json(folder / "scenes_live.json.gz")
    outcomes = {r["id"]: r for r in runs.read_json(folder / f"outcomes_{tag}.json.gz")["rows"]}
    read = [r for r in live["results"] if r["read"]]
    rows = []
    for r in read:
        out = outcomes.get(f"{key}-{r['task']['id']}")
        if out is None or not out.get("scripted"):
            continue
        scene = from_spec(r["scene"])
        rows.append(
            dict(
                sentence=r["sentence"],
                group=planned[r["sentence"]]["group"],
                relation=r["task"]["contract"]["relation"],
                seen_name=r["name_in_training_list"],
                size_class=size_class(sorted(json.loads(r["scene"])["object"]["size_m"])),
                scene=scene,
                policy=out["policy"],
                failed=out.get("failed", {}),
            )
        )
    names = (
        sorted(p for p in next(iter(outcomes.values()))["policy"] if policies is None or p in policies)
        if outcomes
        else []
    )
    solved = lambda r: sum(bool(r["policy"].get(p)) for p in names)  # noqa: E731

    def by(field):
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        return {
            str(k): rate(sum(solved(r) for r in v), len(v) * len(names))
            for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))
        }

    x = np.array([[fn(r["scene"]) for fn in FEATURES.values()] for r in rows for _ in names])
    y = np.array([bool(r["policy"].get(p)) for r in rows for p in names])
    found = []
    for k, name in enumerate(FEATURES):
        got = regions.best_threshold(x[:, k], y) if len(y) >= 2 * regions.MIN_SIDE else None
        if got and got[1] * len(FEATURES) < regions.ALPHA:
            found.append(
                dict(
                    quantity=name,
                    threshold=round(got[2], 1),
                    at_or_below=got[3],
                    above=got[4],
                    chi_square=round(got[0], 1),
                )
            )
    hardest = sorted(rows, key=lambda r: (solved(r), r["sentence"]))
    first = lambda r, p: next((STEPS[k] for k in STEPS if k in r["failed"].get(p, [])), None)  # noqa: E731
    stopped = collections.Counter(first(r, p) for r in rows for p in names if not r["policy"].get(p) and first(r, p))
    where = [
        dict(
            sentence=r["sentence"],
            group=r["group"],
            stopped=sorted({first(r, p) for p in names if not r["policy"].get(p) and first(r, p)}),
        )
        for r in hardest
        if solved(r) < len(names) and r["failed"]
    ]
    return dict(
        key=key,
        tag=tag,
        policies=names,
        sentences=len(live["results"]),
        read=len(read),
        writing=live["meta"],
        usable=dict(
            tuned=sum(r["checks"]["usable"] for r in read),
            base=sum(r["base_checks"]["usable"] for r in read),
            tuned_passed=sum(r["checks"]["passed"] for r in read),
            base_passed=sum(r["base_checks"]["passed"] for r in read),
        ),
        scenes_run=len(outcomes),
        scenes_the_scripted_controller_solves=len(rows),
        overall=rate(sum(solved(r) for r in rows), len(rows) * len(names)),
        by_group=by("group"),
        by_relation=by("relation"),
        by_size_class=by("size_class"),
        by_name_seen_in_training=by("seen_name"),
        weak_regions=sorted(found, key=lambda f: -f["chi_square"]),
        failures_by_step=dict(stopped.most_common()),
        failed_tasks=where,
        failed_by_every_policy=[r["sentence"] for r in hardest if solved(r) == 0][:40],
    )


def lines(result):
    w, u = result["writing"], result["usable"]
    out = [
        f"BREADTH  {result['key']}   policies {', '.join(result['policies'])}",
        "",
        "THE TASKS AND THEIR SCENES",
        f"  {result['sentences']} task sentences from the planner; the task parser reads {result['read']}.",
        f"  A usable scene: tuned Gemma {u['tuned']} of {result['read']} ({u['tuned_passed']} pass the full checker), base Gemma {u['base']} ({u['base_passed']}).",
        f"  Writing them took {w['tuned_seconds_without_base']} s of GPU after {w['model_load_seconds']} s to load the model: about {w['estimated_dollars_tuned_only']} dollars.",
        f"  {result['scenes_run']} scenes run; the scripted controller solves {result['scenes_the_scripted_controller_solves']}. The rates below are over those.",
        "",
        f"WHAT THE POLICY CAN DO   overall {result['overall']['percent']}% of {result['overall']['n']} runs ({result['overall']['interval'][0]} to {result['overall']['interval'][1]})",
    ]
    for title, table in (
        ("by the planner's group", result["by_group"]),
        ("by relation", result["by_relation"]),
        ("by the object's size class", result["by_size_class"]),
        ("object name seen in the model's training", result["by_name_seen_in_training"]),
    ):
        out.append(f"  {title}:")
        out += [
            f"      {name[:34]:34} {r['percent']:5.1f}%  of {r['n']:4} runs  ({r['interval'][0]} to {r['interval'][1]})"
            for name, r in sorted(table.items(), key=lambda kv: kv[1]["percent"])
        ]
    out += ["", "WEAK REGIONS (found and measured on the same scenes, so the rates overstate them)"]
    out += [
        f"      {f['quantity']:42} <= {f['threshold']:6.1f}: {f['at_or_below']['percent']:5.1f}% (n {f['at_or_below']['n']})   above: {f['above']['percent']:5.1f}% (n {f['above']['n']})"
        for f in result["weak_regions"]
    ] or ["      none"]
    if result["failures_by_step"]:
        out += ["", "WHERE IN THE TASK A FAILED RUN STOPPED"] + [
            f"      {step:40} {n:4} runs" for step, n in result["failures_by_step"].items()
        ]
        out += ["", f"EVERY TASK WITH A FAILED RUN ({len(result['failed_tasks'])})"] + [
            f"      {w['sentence'][:44]:44} [{w['group'][:24]}]  {'; '.join(w['stopped'])}"
            for w in result["failed_tasks"]
        ]
    else:
        out += ["", f"TASKS NO POLICY SOLVED ({len(result['failed_by_every_policy'])} shown)"] + [
            f"      {s}" for s in result["failed_by_every_policy"]
        ]
    return out
