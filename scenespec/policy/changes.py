"""Policy test add-on: how the all-scenes policy does when a seed task is changed (a descriptive report with no pass
or fail rule; DECISIONS.md, 2026-12-07). No model runs here.

  tasks    100 seed tasks and their changed versions, as one task file for the eval command
  report   the table and chart from the CPU job's rows (scenespec/cloud/policy_job.py --mode changes)

Seeds: DROID task labels with a training name, scene verified, stage 4 passed, drawn from the policy test's test set
two (scenes the policy did not train on), the first 100 in hash order. Changed sentences, one of each kind per seed:
  new_object   the seed sentence with its object phrase replaced by a name of policy test set one (a name in no
               policy training scene) that has a size range on file and can fit the seed's target
  new_target   the seed sentence with its target phrase replaced by another target word of the same relation that
               the object can fit
  new_layout   the same object, target and relation in a reworded sentence from the generator's grammar. The model
               answers greedily, so the same sentence would give the same scene; a reworded one may or may not move
               things. Scenes whose spec equals the seed's v12 scene are counted and reported apart.
  seed         the seed sentence itself, so that every scene of the report is written by the same model

    python -m scenespec.policy.changes tasks --scenes <scale run scenes.jsonl> --out scenespec/policy/changes_tasks_v0.jsonl
    python -m scenespec.policy.changes report --rows <rows.json> --tasks scenespec/policy/changes_tasks_v0.jsonl --test_rows <policy test rows.json> --out scenespec/results/policy_changes_v0.json --material competition/writeup_material
"""
import argparse
import collections
import csv
import json
import random
from pathlib import Path

from scenespec.geometry import Contract, unsupported_reason
from scenespec.make_items import CONTAINERS, FROM, JOIN, PICK, PLACE, RELATION, SURFACES, task_row
from scenespec.policy.split import order
from scenespec.size_lookup import load_chain
from scenespec.tasks.build_swaps import can_hold
from scenespec.tasks.parse import parse

SEEDS = 100
KINDS = (("seed", "Seed task (same sentence)"), ("new_layout", "Same task, reworded sentence"), ("new_target", "Same object, different target"), ("new_object", "New object, same target"))


def reads(text, object_phrase, target, relation):
    read = parse(text)
    return read.ok and read.object_phrase == object_phrase and read.target == target and read.relation == relation


def reword(row, rng):
    """A sentence of the generator's grammar for the same object phrase, target phrase and relation, not the seed's."""
    for _ in range(200):
        place, rel = rng.choice(PLACE), rng.choice(RELATION[row["relation"]])
        text = f'{place} the {row["object"]} {rel} the {row["target"]}' if rng.random() < 0.5 else f'{rng.choice(PICK)} the {row["object"]}{rng.choice(FROM)}{rng.choice(JOIN)} {place} it {rel} the {row["target"]}'
        if text != row["task"] and reads(text, row["object"], row["target"].split()[-1], row["relation"]) and parse(text).target_phrase == row["target"]:
            return text
    return None


def step_tasks(args):
    objects, targets = load_chain()
    split = json.loads((Path(__file__).parent / "split_v0.json").read_text())
    by_id = {r["id"]: r for r in (json.loads(line) for line in Path(args.scenes).read_text().splitlines() if line.strip())}
    one_names = sorted({by_id[i]["object_name"] for i in split["test_one"]}, key=order)
    usable = lambda name, target, relation: (name in objects and target in targets and unsupported_reason(Contract(name, target, relation, name, target), dict(objects=objects, targets=targets)) is None      # noqa: E731
                                              and can_hold(objects[name], targets[target], relation))
    pool = [by_id[i] for i in split["test_two"] if by_id[i]["source"].startswith("DROID") and by_id[i]["name_in_training_list"] and by_id[i]["task"].count(by_id[i]["object"]) == 1 and by_id[i]["task"].count(by_id[i]["target"]) == 1]
    out, counts, taken, seeds = [], collections.Counter(), set(), 0
    used = {r["task"] for r in pool}          # no changed sentence may equal a seed sentence or another changed sentence
    for row in pool:
        if seeds == SEEDS:
            break
        target, relation, rng = row["target"].split()[-1], row["relation"], random.Random("changes_v0:" + row["id"])
        if not usable(row["object_name"], target, relation):
            counts["seed skipped: no size range on file or parser"] += 1
            continue
        made = {"seed": (row["task"], row["object_name"], target)}
        new_name = next((n for n in sorted(one_names, key=lambda n: order(row["id"] + n)) if n not in taken and usable(n, target, relation) and row["task"].replace(row["object"], n) not in used and reads(row["task"].replace(row["object"], n), n, target, relation)), None)
        if new_name:
            made["new_object"] = (row["task"].replace(row["object"], new_name), new_name, target)
        words = [t for t in sorted(CONTAINERS if relation == "in" else SURFACES, key=lambda t: order(row["id"] + t)) if t != target and usable(row["object_name"], t, relation)
                 and row["task"].replace(row["target"], t) not in used and reads(row["task"].replace(row["target"], t), row["object"], t, relation)]
        if words:
            made["new_target"] = (row["task"].replace(row["target"], words[0]), row["object_name"], words[0])
        text = next((t for t in (reword(row, rng) for _ in range(20)) if t and t not in used and t != (made.get("new_target") or ("",))[0]), None)
        if text:
            made["new_layout"] = (text, row["object_name"], target)
        if len(made) < 4:
            counts["seed skipped: a changed sentence could not be built"] += 1
            continue
        taken.add(new_name)
        used.update(text for text, _, _ in made.values())
        seeds += 1
        for kind, (text, name, target_name) in made.items():
            out.append(dict(id=f'chg_{seeds - 1:03d}_{kind}', kind=kind, seed=row["id"], **task_row(text, name, target_name, "eval_seen" if kind != "new_object" else "eval_unseen_object")))
            counts[kind] += 1
    assert len({r["text"] for r in out}) == len(out)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in out))
    print(json.dumps(dict(pool=len(pool), seeds=seeds, sentences=len(out), counts=dict(counts), seed_object_names=len({r["object_name"] for r in out if r["kind"] == "seed"}),
                          new_object_names=len({r["object_name"] for r in out if r["kind"] == "new_object"}), relation=dict(collections.Counter(r["contract"]["relation"] for r in out if r["kind"] == "seed")))))


def step_report(args):
    import matplotlib      # noqa: PLC0415 - only the report draws

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt      # noqa: PLC0415

    rows, tasks = json.loads(Path(args.rows).read_text()), {r["id"]: r for r in (json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip())}
    seed_spec = {tasks[r["id"]]["seed"]: r.get("spec") for r in rows if tasks[r["id"]]["kind"] == "seed"}
    policies = sorted({k for r in rows for k in r.get("policy", {})})
    table = {}
    for kind, label in KINDS:
        mine = [r for r in rows if tasks[r["id"]]["kind"] == kind]
        kept = [r for r in mine if r["verified"]]
        cell = dict(label=label, sentences=len(mine), verified_through_stage_3=len(kept), dropped=len(mine) - len(kept), scripted_controller=dict(judged=sum(r["stage4"] is not None for r in kept), passed=sum(r["stage4"] is True for r in kept)),
                    policy={p: dict(passed=sum(r["policy"][p] for r in kept), of=len(kept), percent=round(100 * sum(r["policy"][p] for r in kept) / max(1, len(kept)), 1)) for p in policies})
        cell["policy_mean_percent"] = round(sum(v["percent"] for v in cell["policy"].values()) / max(1, len(policies)), 1)
        cell["scripted_percent"] = round(100 * cell["scripted_controller"]["passed"] / max(1, cell["scripted_controller"]["judged"]), 1)
        if kind == "new_layout":
            cell["same_spec_as_the_seed_scene"] = sum(r.get("spec") == seed_spec.get(tasks[r["id"]]["seed"]) for r in kept)
            moved = [r for r in kept if r.get("spec") != seed_spec.get(tasks[r["id"]]["seed"])]
            cell["only_scenes_that_differ_from_the_seed"] = dict(scenes=len(moved), policy_mean_percent=round(sum(100 * sum(r["policy"][p] for r in moved) / max(1, len(moved)) for p in policies) / max(1, len(policies)), 1))
        table[kind] = cell
    out = dict(note="Policy test add-on: a descriptive report with no pass or fail rule. Seeds: 100 DROID task labels with training names from policy test set two. Every scene here is written by the official model (v12 seed 0 with the donor vote); "
                    "the policy was trained on scale-run scenes written by the v11 adapter. Kept: scenes that pass stage 1, the stage 2 checks that need no size reference and stage 3. Policy: trained on all 4,583 scenes, closed loop, success is the stage 4 test.",
               kinds=table)
    if args.test_rows:
        seeds = {tasks[k]["seed"] for k in tasks}
        old = [r for r in json.loads(Path(args.test_rows).read_text()) if r["id"] in seeds and r["policy"].startswith("nall")]
        out["seed_scenes_of_the_scale_run_v11"] = dict(scenes=len(seeds), policy={p: sum(r["success"] for r in old if r["policy"] == p) for p in sorted({r["policy"] for r in old})}, scripted_controller="100 percent by selection")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    material = Path(args.material)
    header = ["kind of change", "sentences", "kept (verified through stage 3)", "scripted controller, percent"] + [f"policy {p}, percent" for p in policies] + ["policy, mean percent"]
    lines = [[c["label"], c["sentences"], c["verified_through_stage_3"], c["scripted_percent"]] + [c["policy"][p]["percent"] for p in policies] + [c["policy_mean_percent"]] for c in table.values()]
    with open(material / "12_policy_changes.csv", "w", newline="") as file:
        csv.writer(file).writerows([header] + lines)
    text = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(v) for v in line) + " |" for line in lines]
    text += ["", "Descriptive report, no pass or fail rule. Scenes written by the official model; the policy was trained on scenes written by the earlier v11 adapter. Success is the stage 4 test.", "Where the test scenes came from: every scene here was written by the official model (v12 seed 0 with the donor vote) for the seed sentence or its changed version, and kept when it passed stages 1 to 3; no scene was filtered on stage 4.", "Source: scenespec/results/policy_changes_v0.json (scenespec/policy/changes.py)."]
    (material / "12_policy_changes.md").write_text("\n".join(text) + "\n")
    figure, axis = plt.subplots(figsize=(8, 4.6), dpi=150)
    labels = [c["label"].replace(", ", ",\n") for c in table.values()]
    xs = range(len(labels))
    for offset, key, colour, name in ((-0.2, "scripted_percent", "#9aa0a6", "Scripted controller (ceiling)"), (0.2, "policy_mean_percent", "#1a73e8", "Learned policy, all training scenes (mean of two seeds)")):
        values = [c[key] for c in table.values()]
        axis.bar([x + offset for x in xs], values, 0.38, color=colour, label=name)
        for x, v in zip(xs, values):
            axis.annotate(f"{v:g}", (x + offset, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)
    axis.set_xticks(list(xs))
    axis.set_xticklabels(labels, fontsize=9)
    axis.set_ylabel("Scenes where the task is done (percent)")
    axis.set_ylim(0, 112)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower left", fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(material / "12_policy_changes.png")
    print(json.dumps({k: (c["sentences"], c["verified_through_stage_3"], c["scripted_percent"], c["policy_mean_percent"]) for k, c in table.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("tasks", "report"))
    ap.add_argument("--scenes")
    ap.add_argument("--rows")
    ap.add_argument("--tasks")
    ap.add_argument("--test_rows", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--material")
    args = ap.parse_args()
    step_tasks(args) if args.step == "tasks" else step_report(args)


if __name__ == "__main__":
    main()
