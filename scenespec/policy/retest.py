"""Policy retest on resampled layouts (DECISIONS.md, 2026-12-07 evening): training, local closed-loop runs, correction
rounds with the scripted controller as the teacher. Everything runs on this machine's processor.

    python -m scenespec.policy.retest train --pile <pile folder> --order <split json> --out <weights folder> [--sizes 50,200,1000,all --seeds 0,1]
    python -m scenespec.policy.retest run --scenes <jsonl> --weights <a.npz,b.npz> --out <rows.json> [--scripted] [--ids <json list>]
    python -m scenespec.policy.retest correct --pile <pile folder> --order <split json> --weights <folder with nall_s0.npz, nall_s1.npz> --test <first neutral test jsonl> --out <folder>
"""
import argparse
import collections
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scenespec.policy.train import keep_frames, load, train

ROUNDS, ROUND_SCENES, TARGET_PERCENT, TIME_BOX_S, WINDOW = 5, 1000, 70.0, 3 * 3600, 20
OPENING_WEIGHT_M, TIE_M = 0.1, 0.001


def relation_of(scene):
    return scene["relation"] if "relation" in scene else scene["contract"]["relation"]


def run_one(job):
    """Policies (and the scripted controller) in one scene. With `teacher`, each policy's visited states come back with
    the scripted controller's command at the nearest frame of its own recording of the scene."""
    from scenespec.compile import build_scene      # noqa: PLC0415 - mujoco is needed only in the workers
    from scenespec.controller import run_controller      # noqa: PLC0415
    from scenespec.policy.env import Mlp, record, run_policy      # noqa: PLC0415
    from scenespec.spec import parse_spec      # noqa: PLC0415

    warnings.filterwarnings("ignore")
    spec = parse_spec(job["spec"])
    model = build_scene(spec, Path(job["menagerie"]))
    row = dict(id=job["id"], policy={}, failed={})
    if job.get("scripted"):
        checks, _ = run_controller(model, spec, job["relation"])
        row["scripted"], row["scripted_failed"] = all(checks.values()), [k for k, v in checks.items() if not v]
    reference = None
    if job.get("teacher"):
        checks, states, actions = record(model, spec, job["relation"])
        reference = keep_frames(states, actions) if states is not None and all(checks.values()) else None
        row["pairs"] = {}
    for path in job["weights"]:
        policy, visited = Mlp(dict(np.load(path))), []

        def act(state, policy=policy, visited=visited):
            visited.append(state)
            return policy(state)

        checks, _ = run_policy(model, spec, job["relation"], act)
        name = Path(path).stem
        row["policy"][name], row["failed"][name] = all(checks.values()), [k for k, v in checks.items() if not v]
        if reference is not None and visited:
            ref_states, ref_actions = reference
            labels, last = [], 0
            for state in visited:          # the nearest recorded frame, forward only, within WINDOW frames of the last match
                window = ref_states[last: last + WINDOW + 1]
                distance = np.linalg.norm(window[:, 0:3] - state[0:3], axis=1) + OPENING_WEIGHT_M * np.abs(window[:, 5] - state[5]) + np.linalg.norm(window[:, 6:9] - state[6:9], axis=1)
                last += int(np.flatnonzero(distance <= distance.min() + TIE_M)[-1])          # among frames as near, the latest: a stalled state is labelled with what comes next
                labels.append(ref_actions[last])
            row["pairs"][name] = (np.array(visited, np.float32), np.array(labels, np.float32))
    return row


def run(scenes, weights, menagerie, scripted=False, teacher=False):
    jobs = [dict(id=s["id"], spec=s["spec"], relation=relation_of(s), menagerie=str(menagerie), weights=[str(w) for w in weights], scripted=scripted, teacher=teacher) for s in scenes]
    with ProcessPoolExecutor(8) as pool:
        return list(pool.map(run_one, jobs, chunksize=4))


def percent(rows, name):
    return round(100 * sum(r["policy"][name] for r in rows) / len(rows), 1)


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def ordered(pile, order):
    """(data, ids of recorded scenes in the policy test's hash order)."""
    data, _ = load(pile)
    return data, [i for i in json.loads(Path(order).read_text())["train"] if i in data]


def step_train(args):
    data, ids = ordered(args.pile, args.order) if args.order else (load(args.pile)[0], None)
    ids = ids if ids is not None else sorted(data)
    out, report = Path(args.out), {}
    out.mkdir(parents=True, exist_ok=True)
    for size in args.sizes.split(","):
        chosen = ids if size == "all" else ids[: int(size)]
        states, actions = np.concatenate([data[i][0] for i in chosen]), np.concatenate([data[i][1] for i in chosen])
        for seed in (int(s) for s in args.seeds.split(",")):
            start = time.time()
            weights, _ = train(states, actions, seed, "cpu")
            name = f"{args.prefix}{size}_s{seed}"
            np.savez(out / f"{name}.npz", **weights)
            report[name] = dict(training_scenes=len(chosen), pairs=len(states), seconds=round(time.time() - start, 1))
            print(name, report[name], flush=True)
    (out / f"{args.prefix}training.json").write_text(json.dumps(report, indent=1) + "\n")


def step_run(args):
    scenes = read(args.scenes)
    if args.ids:
        wanted = set(json.loads(Path(args.ids).read_text()))
        scenes = [s for s in scenes if s["id"] in wanted]
    rows = run(scenes, args.weights.split(","), args.menagerie, scripted=args.scripted)
    Path(args.out).write_text(json.dumps(rows) + "\n")
    summary = {name: [sum(r["policy"][name] for r in rows), len(rows), percent(rows, name)] for name in rows[0]["policy"]}
    if args.scripted:
        summary["scripted controller"] = [sum(r["scripted"] for r in rows), len(rows), round(100 * sum(r["scripted"] for r in rows) / len(rows), 1)]
    print(json.dumps(summary))


def step_correct(args):
    data, ids = ordered(args.pile, args.order)
    scenes = {s["id"]: s for s in read(Path(args.pile) / "scenes.jsonl")}
    test, out = read(args.test), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = ("nall_s0", "nall_s1")
    base = (np.concatenate([data[i][0] for i in ids]), np.concatenate([data[i][1] for i in ids]))
    extra = {name: [] for name in names}
    weights = {name: Path(args.weights) / f"{name}.npz" for name in names}
    start, log = time.time(), []
    rows = run(test, list(weights.values()), args.menagerie)
    log.append(dict(round=0, first_neutral_test={name: percent(rows, name) for name in names}, pairs={name: len(base[0]) for name in names}, minutes=0.0))
    print(json.dumps(log[-1]), flush=True)
    for k in range(1, ROUNDS + 1):
        mean = sum(log[-1]["first_neutral_test"].values()) / len(names)
        if mean >= TARGET_PERCENT or time.time() - start > TIME_BOX_S:
            break
        chosen = [scenes[ids[(j % len(ids))]] for j in range((k - 1) * ROUND_SCENES, k * ROUND_SCENES)]
        stems = {name: Path(weights[name]).stem for name in names}          # the rows name each policy by its weights file
        visited = run(chosen, list(weights.values()), args.menagerie, teacher=True)
        training_success = {name: percent(visited, stems[name]) for name in names}
        for name in names:
            pairs = [r["pairs"][stems[name]] for r in visited if stems[name] in r.get("pairs", {})]
            extra[name].append((np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])))
            states, actions = np.concatenate([base[0]] + [e[0] for e in extra[name]]), np.concatenate([base[1]] + [e[1] for e in extra[name]])
            new, _ = train(states, actions, int(name[-1]), "cpu")
            weights[name] = out / f"round{k}_{name}.npz"
            np.savez(weights[name], **new)
        rows = run(test, list(weights.values()), args.menagerie)
        log.append(dict(round=k, first_neutral_test={name: percent(rows, f"round{k}_{name}") for name in names}, policy_success_in_the_round_scenes_before_retraining=training_success,
                        pairs={name: int(len(base[0]) + sum(len(e[0]) for e in extra[name])) for name in names}, minutes=round((time.time() - start) / 60, 1)))
        print(json.dumps(log[-1]), flush=True)
    mean = sum(log[-1]["first_neutral_test"].values()) / len(names)
    stopped = "reached 70 percent" if mean >= TARGET_PERCENT else "the 3 hour time box" if time.time() - start > TIME_BOX_S else f"{ROUNDS} rounds run"
    for name in names:          # the final policies under fixed names
        np.savez(out / f"final_{name}.npz", **dict(np.load(weights[name])))
    (out / "rounds.json").write_text(json.dumps(dict(rounds=log, rounds_run=len(log) - 1, stopped_because=stopped, round_scenes=ROUND_SCENES, window_frames=WINDOW), indent=1) + "\n")
    print(json.dumps(dict(rounds_run=len(log) - 1, stopped_because=stopped)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("train", "run", "correct"))
    ap.add_argument("--pile")
    ap.add_argument("--order", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="50,200,1000,all")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--prefix", default="n")
    ap.add_argument("--scenes")
    ap.add_argument("--weights")
    ap.add_argument("--ids", default="")
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--test")
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    dict(train=step_train, run=step_run, correct=step_correct)[args.step](args)


if __name__ == "__main__":
    main()
