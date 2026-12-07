"""Training rows for spec v1, built with no model from single object scenes that already passed the checker.

A verified v0 training row gives the target, the relation and one object with its pose. More objects (1 to 3 for a
clutter task, 1 for a two object task) come with sizes from their own verified rows and are placed by trial where
nothing overlaps. A row is kept only if checker v1 passes it on stages 1 to 3. Training names only: every object name
has a scene row in the official training set (scenespec/data/train_names_v12.json).

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.multi.build_rows scenes     # the verified v1 scenes
    python -m scenespec.multi.build_rows rows                                         # official set v12 plus the v1 rows
"""
import argparse
import collections
import hashlib
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scenespec.geometry import START_GAP_M
from scenespec.large_files import ensure
from scenespec.multi.geometry import ContractV1, footprints_apart, placements
from scenespec.multi.prompt import build_prompt
from scenespec.multi.sentences import clutter_sentence, parse_v1, two_sentence
from scenespec.multi.spec import NamedObject, SceneSpecV1, dump_spec
from scenespec.size_lookup import load_chain
from scenespec.spec import X_M, Y_M, parse_spec

DATA, OUT = Path(__file__).parents[1] / "data", Path(__file__).parent / "data"
SEED, PER_KIND, TRIES, PLACE_TRIES, CHUNK = 20261207, 3000, 13000, 80, 100
BUILD_GAP_M, EDGE_M = 0.02, 0.02          # rows are built with more room than the checker asks for


def pool():
    """([base rows], {name: [(size, yaw)]}): verified single object rows whose object phrase is the name itself."""
    names = set(json.loads((DATA / "train_names_v12.json").read_text())["names"])
    objects, targets = load_chain()
    rows = [json.loads(line) for f in ("sft_v3u_verified.jsonl", "sft_v12_scenes_verified.jsonl") for line in (DATA / f).read_text().splitlines() if line.strip()]
    base, sizes = [], collections.defaultdict(list)
    for r in rows:
        name = r["object_name"]
        if r["contract"]["object"] != name or name not in names or name not in objects or r["target_name"] not in targets or " and " in name:
            continue
        o = r["spec"]["object"]
        ref = objects[name]
        if not all((lo is None or v >= lo) and (hi is None or v <= hi) for v, lo, hi in zip(sorted(o["size_m"]), ref["low"], ref["high"])):
            continue
        base.append(dict(id=r["id"], name=name, target_name=r["target_name"], contract=r["contract"], spec=r["spec"]))
        sizes[name].append((o["size_m"], o["yaw_rad"]))
    return base, dict(sizes)


def place(rng, spec_objects, target, size, yaw, name):
    """A NamedObject at a free spot, or None."""
    import math      # noqa: PLC0415

    outer = (target.half_m + (0.006 if target.kind == "container" else 0.0)) * (math.sqrt(2) if target.footprint == "square" else 1.0)
    for _ in range(PLACE_TRIES):
        o = NamedObject(name=name, shape="box", size_m=tuple(size), xy_m=(round(rng.uniform(X_M[0] + EDGE_M, X_M[1] - EDGE_M), 2), round(rng.uniform(Y_M[0] + EDGE_M, Y_M[1] - EDGE_M), 2)), yaw_rad=yaw)
        if math.dist(o.xy_m, target.xy_m) - math.hypot(size[0], size[1]) / 2 - outer < START_GAP_M + 0.005:
            continue
        if all(footprints_apart(o, other, BUILD_GAP_M) for other in spec_objects):
            return o
    return None


def candidate(job):
    """One try at a row: dict or None. `job`: (kind, index, base row, sizes of the names it may add)."""
    kind, index, b, extra = job
    rng = random.Random(f"{SEED}:{kind}:{index}")
    v0 = parse_spec(json.dumps(b["spec"]))
    first = NamedObject(name=b["name"], shape="box", size_m=v0.object.size_m, xy_m=v0.object.xy_m, yaw_rad=v0.object.yaw_rad)
    objects, relation = [first], b["contract"]["relation"]
    for name, (size, yaw) in extra:
        o = place(rng, objects, v0.target, size, yaw, name)
        if o is None:
            return None
        objects.append(o)
    task = [first.name] if kind == "clutter" else [o.name for o in objects]
    rng.shuffle(objects)
    if kind == "two":
        rng.shuffle(task)
    spec = SceneSpecV1(objects=tuple(objects), target=v0.target, task_objects=tuple(task))
    if placements(spec) is None:
        return None
    names = [o.name for o in objects]
    text = clutter_sentence(rng, names, task[0], b["contract"]["target"], relation) if kind == "clutter" else two_sentence(rng, task[0], task[1], b["contract"]["target"], relation)
    read = parse_v1(text)
    if not (read["ok"] and read["kind"] == kind and read["objects"] == (names if kind == "clutter" else task) and read["task"] == task and read["target_phrase"] == b["contract"]["target"] and read["relation"] == relation):
        return None
    return dict(id=f"multi_v1_{kind}_{index:05d}", kind=kind, text=text, contract=dict(objects=names if kind == "clutter" else task, task=task, target=b["contract"]["target"], relation=relation),
                target_name=b["target_name"], spec=json.loads(dump_spec(spec)), built_from=b["id"])


def verify(chunk):
    import importlib      # noqa: PLC0415 - mujoco is needed only here

    sim, checker = importlib.import_module("scenespec.multi.sim"), importlib.import_module("scenespec.multi.checker")
    rows, sizes, menagerie = chunk
    out = []
    for row in rows:
        c = row["contract"]
        contract = ContractV1(objects=tuple((n, n) for n in c["objects"]), task=tuple(c["task"]), target=c["target"], relation=c["relation"], target_name=row["target_name"])
        report = checker.check_output(json.dumps(row["spec"]), contract, sizes, sim=lambda spec, relation: sim.check_sim(spec, relation, Path(menagerie)))
        out.append((row, report["passed"], report["reason"]))
    return out


def step_scenes(args):
    base, sizes = pool()
    objects, targets = load_chain()
    names = sorted(sizes)
    kept, failed, texts = [], collections.Counter(), set()
    for kind in ("clutter", "two"):
        rng, jobs = random.Random(f"{SEED}:{kind}"), []
        for index in range(TRIES):
            b = rng.choice(base)
            others = rng.sample([n for n in names if n != b["name"] and n != b["target_name"]], 3)
            extra = [(n, rng.choice(sizes[n])) for n in others[: (rng.choice((1, 2, 3)) if kind == "clutter" else 1)]]
            jobs.append((kind, index, b, extra))
        made = [r for r in map(candidate, jobs) if r]
        fresh = []
        for r in made:
            if r["text"] not in texts:
                texts.add(r["text"])
                fresh.append(r)
        fresh = fresh[: int(PER_KIND * 1.6)]
        ref = lambda rows: dict(objects={n: objects[n] for r in rows for n in r["contract"]["objects"]}, targets={r["target_name"]: targets[r["target_name"]] for r in rows})      # noqa: E731
        chunks = [(fresh[i: i + CHUNK], ref(fresh[i: i + CHUNK]), args.menagerie) for i in range(0, len(fresh), CHUNK)]
        good = []
        with ProcessPoolExecutor(10) as pool_:
            for result in pool_.map(verify, chunks):
                for row, passed, reason in result:
                    if passed:
                        good.append(row)
                    else:
                        failed[f"{kind}: {reason.split(',')[0]}"] += 1
        print(kind, dict(tries=TRIES, built=len(made), distinct=len(fresh), passed=len(good)), flush=True)
        kept += good[:PER_KIND]
    (OUT / "sft_multi_v1_verified.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    print(json.dumps(dict(rows=len(kept), by_kind=collections.Counter(r["kind"] for r in kept), objects_per_row=dict(sorted(collections.Counter(len(r["spec"]["objects"]) for r in kept).items())),
                          names_used=len({n for r in kept for n in r["contract"]["objects"]}), base_rows=len(base), names_available=len(names), failed=dict(failed))))


def step_rows(args):
    message = lambda role, content: dict(role=role, content=content, tool_calls=None)      # noqa: E731
    official = [json.loads(line) for line in Path(ensure((DATA / "sft_v12.jsonl").resolve())).read_text().splitlines() if line.strip()]
    v1 = [json.loads(line) for line in (OUT / "sft_multi_v1_verified.jsonl").read_text().splitlines() if line.strip()]
    rows = official + [dict(prompt=[message("user", build_prompt(r["text"], r["contract"])), message("assistant", json.dumps(r["spec"]))], tools=None) for r in v1]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (OUT / "sft_multi_v1.jsonl").write_text(text)
    longest = max(len(r["prompt"][0]["content"]) + len(r["prompt"][1]["content"]) for r in rows[len(official):])
    summary = dict(rows=len(rows), official_v12_rows=len(official), v1_rows=len(v1), v1_by_kind=collections.Counter(r["kind"] for r in v1), longest_v1_row_characters=longest, sha256=hashlib.sha256(text.encode()).hexdigest())
    (OUT / "sft_multi_v1_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("scenes", "rows"))
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    step_scenes(args) if args.step == "scenes" else step_rows(args)


if __name__ == "__main__":
    main()
