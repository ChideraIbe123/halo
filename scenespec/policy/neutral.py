"""Neutral test for the policy work: 500 scenes that no model wrote (DECISIONS.md, 2026-12-07). A descriptive report.

  build    draw scenes at random and keep those the v0 checker passes on stages 1 to 3 with the size references
  report   the table and chart from the CPU job's rows (scenespec/cloud/policy_job.py --mode changes)

One draw (seed 20261209, one random stream per draw number):
  name      an object name that is in no scale-run task sentence (so in no policy training scene and in none of the
            three yield piles, which all come from scale-run sentences), with a size range on file, supported by the
            scorer, read by the parser; drawn without replacement
  size      each sorted extent log-uniform inside its range on file (cut to the spec's bounds, whole millimetres); the
            longest is the length, the other two are width and height in random order
  relation  "in" or "on", half each; target a word of the generator's container or surface list, uniform; its half-width
            and height uniform inside the ranges on file (cut to the spec's bounds); round or square, half each
  yaw       0 for half the draws, uniform over the spec's range for the other half
  position  object and target xy uniform over the spec's x and y bounds, redrawn up to 50 times until the checker's
            start gap holds; no model and no existing scene is read

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.policy.neutral build --out scenespec/policy/neutral_v0.jsonl
    python -m scenespec.policy.neutral report --rows <rows.json> --scenes scenespec/policy/neutral_v0.jsonl --out scenespec/results/policy_neutral_v0.json --material competition/writeup_material
"""
import argparse
import collections
import csv
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.geometry import STAGE4_UNSUPPORTED_OBJECTS, Contract, check_geometry, unsupported_reason
from scenespec.make_items import CONTAINERS, FROM, JOIN, PICK, PLACE, RELATION, SURFACES, task_row
from scenespec.size_lookup import load_chain
from scenespec.spec import SIZE_M, TARGET_HALF_M, TARGET_HEIGHT_M, X_M, Y_M, YAW_RAD, parse_spec
from scenespec.tasks.parse import parse

SEED, WANTED, BATCH, POSITION_TRIES = 20261209, 500, 200, 50
TEST_ONE = {"base_plain": 11.6, "base_fewshot": 63.6, "ours": 79.0, "nall_s0": 79.0, "nall_s1": 80.2}          # scenespec/results/policy_v0.json
LABELS = (("base_plain", "Policy from base Gemma's scenes, plain prompt (1,091 recordings)"), ("base_fewshot", "Policy from base Gemma's scenes, few-shot prompt (1,563 recordings)"),
          ("ours", "Policy from our model's scenes, same 2,000 sentences (1,773 recordings)"), ("nall_s0", "All scenes policy, seed 0 (4,583 recordings of our model's scenes)"),
          ("nall_s1", "All scenes policy, seed 1 (4,583 recordings of our model's scenes)"))
WHERE = "Test scenes: 500 scenes that no model wrote; names in no training scene of any policy here, sizes drawn inside the reference range on file, targets from the reviewed target list, positions drawn at random; kept when the v0 checker passes stages 1 to 3."


def name_pool(objects, targets):
    used = {json.loads(line)["object_name"] for line in (Path(__file__).parents[1] / "data" / "scale_tasks_v0.jsonl").read_text().splitlines() if line.strip()}
    sizes = dict(objects=objects, targets=targets)
    ok = lambda n: (n not in used and n not in STAGE4_UNSUPPORTED_OBJECTS and unsupported_reason(Contract(n, "box", "in", n, "box"), sizes) is None      # noqa: E731
                    and parse(f"put the {n} in the box").ok and parse(f"put the {n} in the box").object_phrase == n)
    return sorted(n for n in objects if ok(n))


def inside(rng, low, high, bounds, log=False):
    low, high = max(low if low is not None else bounds[0], bounds[0]), min(high if high is not None else bounds[1], bounds[1])
    low, high = math.ceil(low * 1000 - 1e-9) / 1000, math.floor(high * 1000 + 1e-9) / 1000
    if high < low:
        return None
    value = math.exp(rng.uniform(math.log(low), math.log(high))) if log else rng.uniform(low, high)
    return min(max(round(value, 3), low), high)


def draw(job):
    """One draw: the scene row when the checker passes stages 1 to 3, else the reason it was not kept."""
    import importlib      # noqa: PLC0415 - mujoco is needed only here

    checker, simcheck = importlib.import_module("scenespec.checker"), importlib.import_module("scenespec.simcheck")
    k, name, ref, targets = job["k"], job["name"], job["ref"], job["targets"]
    rng = random.Random(f"{job['seed']}:{k}")
    extents = [inside(rng, lo, hi, SIZE_M, log=True) for lo, hi in zip(ref["low"], ref["high"])]
    if None in extents:
        return dict(k=k, name=name, kept=False, reason="range outside the spec's bounds")
    extents = sorted(extents)
    width, height = rng.sample(extents[:2], 2)
    relation = rng.choice(("in", "on"))
    target = rng.choice(CONTAINERS if relation == "in" else SURFACES)
    half, tall = inside(rng, *targets[target]["half_m"], TARGET_HALF_M), inside(rng, *targets[target]["height_m"], TARGET_HEIGHT_M)
    if half is None or tall is None:
        return dict(k=k, name=name, kept=False, reason="target range outside the spec's bounds")
    footprint = rng.choice(("round", "square"))
    yaw = 0.0 if rng.random() < 0.5 else round(rng.uniform(*YAW_RAD), 3)
    place, rel = rng.choice(PLACE), rng.choice(RELATION[relation])
    text = f"{place} the {name} {rel} the {target}" if rng.random() < 0.5 else f"{rng.choice(PICK)} the {name}{rng.choice(FROM)}{rng.choice(JOIN)} {place} it {rel} the {target}"
    read = parse(text)
    if not (read.ok and read.object_phrase == name and read.target == target and read.relation == relation):
        return dict(k=k, name=name, kept=False, reason="sentence not read back by the parser")
    contract = Contract(object_name=name, target_name=target, object=name, target=read.target_phrase, relation=relation)
    sizes = dict(objects={name: ref}, targets={target: targets[target]})
    spec = dict(version=0, object=dict(shape="box", size_m=[extents[2], width, height], xy_m=[0, 0], yaw_rad=yaw), target=dict(kind="container" if relation == "in" else "surface", footprint=footprint, half_m=half, height_m=tall, xy_m=[0, 0]))
    for _ in range(POSITION_TRIES):
        spec["object"]["xy_m"], spec["target"]["xy_m"] = [round(rng.uniform(*X_M), 3), round(rng.uniform(*Y_M), 3)], [round(rng.uniform(*X_M), 3), round(rng.uniform(*Y_M), 3)]
        if check_geometry(parse_spec(json.dumps(spec)), contract, sizes)["not_in_goal_at_start"]:
            break
    else:
        return dict(k=k, name=name, kept=False, reason="no position with the start gap in 50 tries")
    report = checker.check_output(json.dumps(spec), contract, sizes, sim=lambda s, r: simcheck.check_sim(s, r, Path(job["menagerie"])))
    if not report["passed"]:
        return dict(k=k, name=name, kept=False, reason=report["reason"].split(",")[0])
    return dict(k=k, name=name, kept=True, row=dict(id=f"{job['prefix']}_{k:05d}", spec=json.dumps(spec), yaw_group="yaw 0" if yaw == 0.0 else "yaw drawn", size_source="size table" if "size_table" in ref.get("source", "") else "reviewed file",
                                                   **task_row(text, name, target, "eval_unseen_object")))


def step_build(args):
    objects, targets = load_chain()
    pool = name_pool(objects, targets)
    random.Random(SEED).shuffle(pool)          # the first test's order: its draws are the first names of this order
    if args.seed != SEED:          # a later test: none of the names the first test drew, in a new order
        pool = sorted(pool[args.first_test_draws:])
        random.Random(args.seed).shuffle(pool)
    kept, reasons, drawn = [], collections.Counter(), 0
    with ProcessPoolExecutor(8) as pool_exec:
        while len(kept) < WANTED and drawn < len(pool):
            jobs = [dict(k=k, seed=args.seed, prefix=args.prefix, name=pool[k], ref=objects[pool[k]], targets=targets, menagerie=args.menagerie) for k in range(drawn, min(drawn + BATCH, len(pool)))]
            for result in pool_exec.map(draw, jobs, chunksize=5):          # in draw order, so the count of draws does not depend on timing
                if len(kept) == WANTED:
                    break
                drawn += 1
                if result["kept"]:
                    kept.append(result["row"])
                else:
                    reasons[result["reason"]] += 1
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in kept))
    summary = dict(seed=args.seed, names_in_the_pool=len(pool), drawn=drawn, kept=len(kept), not_kept=dict(reasons.most_common()), relation=dict(collections.Counter(r["contract"]["relation"] for r in kept)),
                   yaw=dict(collections.Counter(r["yaw_group"] for r in kept)), size_source=dict(collections.Counter(r["size_source"] for r in kept)), targets=dict(collections.Counter(r["target_name"] for r in kept).most_common()),
                   distinct_object_names=len({r["object_name"] for r in kept}))
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


def step_report(args):
    import matplotlib      # noqa: PLC0415 - only the report draws

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt      # noqa: PLC0415

    rows = {r["id"]: r for r in json.loads(Path(args.rows).read_text())}
    scenes = [json.loads(line) for line in Path(args.scenes).read_text().splitlines() if line.strip()]
    summary = json.loads(Path(args.scenes).with_suffix(".summary.json").read_text())
    assert len(scenes) == len(rows) and all(rows[s["id"]]["verified"] for s in scenes)

    def share(group, key=None):
        mine = [rows[s["id"]] for s in scenes if group(s)]
        passed = sum((r["stage4"] is True) if key is None else r["policy"][key] for r in mine)
        return dict(passed=passed, of=len(mine), percent=round(100 * passed / max(1, len(mine)), 1))

    groups = dict(all=lambda s: True, **{g: (lambda s, g=g: s["yaw_group"] == g) for g in ("yaw 0", "yaw drawn")}, **{f"relation {r}": (lambda s, r=r: s["contract"]["relation"] == r) for r in ("in", "on")})
    table = {name: dict(scripted_controller=share(group), **{key: share(group, key) for key, _ in LABELS}) for name, group in groups.items()}
    failed = {key: dict(collections.Counter(f for s in scenes for f in rows[s["id"]]["policy_failed"][key])) for key, _ in LABELS}
    out = dict(note="Neutral test of the policy work: a descriptive report with no pass or fail rule. " + WHERE + " The scripted controller is the ceiling and is not 100 by selection here: no scene was filtered on stage 4. Each policy ran once, closed loop; success is the stage 4 test.",
               scenes=summary, policies={key: label for key, label in LABELS}, success=table, failed_checks=failed, test_set_one_percent=TEST_ONE,
               test_set_one_note="Test set one (500 scenes with names in no training scene) was built from scenes our own model wrote, which favours a policy trained on our model's scenes.")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    material = Path(args.material)
    header = ["policy", "neutral test, percent", "passed of 500", "yaw 0, percent", "yaw drawn, percent", "test set one, percent"]
    lines = [["Scripted controller (ceiling)", table["all"]["scripted_controller"]["percent"], table["all"]["scripted_controller"]["passed"], table["yaw 0"]["scripted_controller"]["percent"], table["yaw drawn"]["scripted_controller"]["percent"], "100 (by selection)"]]
    lines += [[label, table["all"][key]["percent"], table["all"][key]["passed"], table["yaw 0"][key]["percent"], table["yaw drawn"][key]["percent"], TEST_ONE[key]] for key, label in LABELS]
    with open(material / "14_policy_neutral.csv", "w", newline="") as file:
        csv.writer(file).writerows([header] + lines)
    text = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(v) for v in line) + " |" for line in lines]
    text += ["", WHERE, f'Drawn {summary["drawn"]}, kept {summary["kept"]}. Yaw 0: {summary["yaw"].get("yaw 0", 0)} scenes; yaw drawn: {summary["yaw"].get("yaw drawn", 0)} scenes. Test set one, for comparison, was built from scenes our own model wrote.',
             'Withdrawn (2026-12-07): the earlier claim that the scenes our model writes train a usable policy. These numbers were measured on scenes our model laid out; the neutral tests are the ones that count.', "",
             "Descriptive report, no pass or fail rule. Source: scenespec/results/policy_neutral_v0.json (scenespec/policy/neutral.py)."]
    (material / "14_policy_neutral.md").write_text("\n".join(text) + "\n")
    figure, axis = plt.subplots(figsize=(9, 4.8), dpi=150)
    names = ["Scripted\ncontroller"] + ["Base Gemma,\nplain prompt", "Base Gemma,\nfew-shot prompt", "Our model,\nsame sentences", "Our model,\nall scenes, seed 0", "Our model,\nall scenes, seed 1"]
    neutral = [table["all"]["scripted_controller"]["percent"]] + [table["all"][key]["percent"] for key, _ in LABELS]
    one = [100.0] + [TEST_ONE[key] for key, _ in LABELS]
    xs = range(len(names))
    for offset, values, colour, label in ((-0.2, one, "#c5cae9", "Test set one (scenes our model wrote)"), (0.2, neutral, "#1a73e8", "Neutral test (scenes no model wrote)")):
        axis.bar([x + offset for x in xs], values, 0.38, color=colour, label=label)
        for x, v in zip(xs, values):
            axis.annotate(f"{v:g}", (x + offset, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
    axis.set_xticks(list(xs))
    axis.set_xticklabels(names, fontsize=8)
    axis.set_xlabel("Whose scenes the policy was trained on")
    axis.set_ylabel("Scenes where the task is done (percent)")
    axis.set_ylim(0, 114)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
    figure.tight_layout()
    figure.savefig(material / "14_policy_neutral.png")
    print(json.dumps({k: {p: v["percent"] for p, v in t.items()} for k, t in table.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("build", "report"))
    ap.add_argument("--rows")
    ap.add_argument("--scenes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--material")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--first_test_draws", type=int, default=660, help="with another seed: the names the first test drew are left out")
    ap.add_argument("--prefix", default="neutral")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    step_build(args) if args.step == "build" else step_report(args)


if __name__ == "__main__":
    main()
