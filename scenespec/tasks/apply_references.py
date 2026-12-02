"""Apply the reviewed size references to every in-scope task: which tasks are supported, which count for the
headline, and which no spec can pass because the reference cannot be written in spec v0.

Nothing here loosens a reference. A task is `impossible_in_spec` when no spec within the spec's bounds passes
stage 2 against its references (searched over a grid of sizes, poses and target sizes).

    python -m scenespec.tasks.apply_references --tasks scenespec/data/droid_tasks_v0.jsonl --sizes scenespec/data/sizes_v1_reviewed.json \
        --test scenespec/data/test_v0.jsonl --out scenespec/data/tasks_v1
"""
import argparse
import collections
import itertools
import json
from pathlib import Path

from scenespec.geometry import SIZE_TOLERANCE, Contract, check_geometry, is_headline, unsupported_reason
from scenespec.spec import SIZE_M, TARGET_HALF_M, TARGET_HEIGHT_M, ObjectSpec, SceneSpec, TargetSpec
from scenespec.tasks.parse import EXCLUDED_OBJECTS

TARGET_KIND = {"in": "container", "on": "surface"}
GRID = 4        # values tried per size, from the low to the high end of what the reference and the spec both allow


def _allowed(low, high, bounds):
    """Values to try for one size: the reference range widened by the checker's tolerance, cut to the spec's bounds.
    Empty when the two do not meet."""
    low = bounds[0] if low is None else max(bounds[0], low * (1 - SIZE_TOLERANCE))
    high = bounds[1] if high is None else min(bounds[1], high * (1 + SIZE_TOLERANCE))
    return [] if low > high else [low + (high - low) * k / (GRID - 1) for k in range(GRID)]


def find_blockers(contract, sizes):
    """[] when some spec passes stage 2, else the stage 2 checks no tried spec could satisfy together, or the name of
    the size that cannot be written at all."""
    ref, target = sizes["objects"][contract.object_name], sizes["targets"][contract.target_name]
    extents = [_allowed(lo, hi, SIZE_M) for lo, hi in zip(ref["low"], ref["high"])]
    halves, heights = _allowed(*target["half_m"], TARGET_HALF_M), _allowed(*target["height_m"], TARGET_HEIGHT_M)
    unwritable = ["object_size_outside_spec_bounds"] * (not all(extents)) + ["target_half_outside_spec_bounds"] * (not halves) + ["target_height_outside_spec_bounds"] * (not heights)
    if unwritable:
        return unwritable
    failed = collections.Counter()
    for size in itertools.product(*extents):
        for pose in set(itertools.permutations(size)):
            for half, height, footprint in itertools.product(halves, heights, ("round", "square")):
                spec = SceneSpec(ObjectSpec("box", pose, (0.45, -0.25), 0.0), TargetSpec(TARGET_KIND[contract.relation], footprint, half, height, (0.45, 0.25)))
                bad = tuple(sorted(name for name, ok in check_geometry(spec, contract, sizes).items() if ok is not True))
                if not bad:
                    return []
                failed[bad] += 1
    return list(min(failed, key=len))


def expressibility(sizes):
    """Per name, the reviewed ranges that reach outside what spec v0 can write."""
    notes = {}
    for name, ref in sizes["objects"].items():
        if ref["low"][2] is None:
            continue
        issues = []
        if ref["low"][2] > SIZE_M[1]:
            issues.append(f"every real length ({ref['low'][2]} to {ref['high'][2]} m) is over the {SIZE_M[1]} m maximum")
        elif ref["high"][2] > SIZE_M[1]:
            issues.append(f"lengths up to {ref['high'][2]} m exceed the {SIZE_M[1]} m maximum")
        if ref["low"][0] <= SIZE_M[0]:
            issues.append(f"thickness from {ref['low'][0]} m sits at or under the {SIZE_M[0]} m minimum")
        if issues:
            notes.setdefault(name, {})["object"] = issues
    for name, ref in sizes["targets"].items():
        issues = []
        if ref["half_m"][0] > TARGET_HALF_M[1]:
            issues.append(f"every real half-width ({ref['half_m'][0]} to {ref['half_m'][1]} m) is over the {TARGET_HALF_M[1]} m maximum")
        elif ref["half_m"][1] > TARGET_HALF_M[1]:
            issues.append(f"half-widths up to {ref['half_m'][1]} m exceed the {TARGET_HALF_M[1]} m maximum")
        if ref["half_m"][0] < TARGET_HALF_M[0]:
            issues.append(f"half-widths from {ref['half_m'][0]} m are under the {TARGET_HALF_M[0]} m minimum")
        if ref["height_m"][1] > TARGET_HEIGHT_M[1]:
            issues.append(f"heights up to {ref['height_m'][1]} m exceed the {TARGET_HEIGHT_M[1]} m maximum")
        if issues:
            notes.setdefault(name, {})["target"] = issues
    return notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--sizes", required=True)
    ap.add_argument("--test", required=True, help="the frozen test set, to report how much of it stays scorable")
    ap.add_argument("--out", required=True, help="path stem: writes <stem>.jsonl and <stem>_summary.json")
    args = ap.parse_args()
    sizes = json.loads(Path(args.sizes).read_text())
    test_texts = {json.loads(line)["text"] for line in Path(args.test).read_text().splitlines() if line.strip()}
    blockers = {}
    rows = []
    with open(args.tasks) as f:
        for line in f:
            task = json.loads(line)
            contract = Contract(object=task["object_phrase"], target=task["target_phrase"], relation=task["relation"], object_name=task["object"], target_name=task["target"])
            status = EXCLUDED_OBJECTS.get(task["object"]) or unsupported_reason(contract, sizes)
            blocked = []
            if status is None:
                key = (task["object"], task["target"], task["relation"])
                if key not in blockers:
                    blockers[key] = find_blockers(contract, sizes)
                blocked = blockers[key]
                status = "impossible_in_spec" if blocked else "supported"
            rows.append(dict(text=task["text"], object=task["object"], object_phrase=task["object_phrase"], target=task["target"], target_phrase=task["target_phrase"],
                             relation=task["relation"], bucket=task["bucket"], in_test=task["text"] in test_texts, status=status, blocked_by=blocked,
                             headline=status == "supported" and is_headline(contract, sizes), episodes=task["episodes"]))
    count = lambda rows_: dict(collections.Counter(r["status"] for r in rows_).most_common())      # noqa: E731
    buckets = sorted({r["bucket"] for r in rows})
    impossible = [r for r in rows if r["status"] == "impossible_in_spec"]
    summary = dict(
        references=sizes["name"], labels=len(rows), by_status=count(rows),
        supported=sum(r["status"] == "supported" for r in rows), supported_headline=sum(r["headline"] for r in rows),
        by_bucket={b: dict(labels=sum(r["bucket"] == b for r in rows), supported=sum(r["bucket"] == b and r["status"] == "supported" for r in rows),
                           headline=sum(r["bucket"] == b and r["headline"] for r in rows)) for b in buckets},
        test_set=dict(tasks=len(test_texts), by_status=count([r for r in rows if r["in_test"]]),
                      by_bucket={b: dict(tasks=sum(r["in_test"] and r["bucket"] == b for r in rows), supported=sum(r["in_test"] and r["bucket"] == b and r["status"] == "supported" for r in rows),
                                         headline=sum(r["in_test"] and r["bucket"] == b and r["headline"] for r in rows)) for b in buckets if any(r["in_test"] and r["bucket"] == b for r in rows)}),
        impossible_in_spec=dict(labels=len(impossible), by_blocker=dict(collections.Counter(",".join(r["blocked_by"]) for r in impossible).most_common()),
                                by_object_target_relation=dict(collections.Counter(f"{r['object']} {r['relation']} {r['target']}" for r in impossible).most_common(40))),
        supported_object_names=len({r["object"] for r in rows if r["status"] == "supported"}),
        no_reference_object_labels=dict(collections.Counter(r["object"] for r in rows if r["status"] == "no_object_size_reference").most_common(15)),
        no_reference_target_labels=dict(collections.Counter(r["target"] for r in rows if r["status"] == "no_target_size_reference").most_common(15)),
        ranges_outside_spec_v0=expressibility(sizes),
        labels_using_a_range_outside_spec_v0=dict(
            object={n: sum(r["object"] == n and r["status"] in ("supported", "impossible_in_spec") for r in rows) for n, v in expressibility(sizes).items() if "object" in v},
            target={n: sum(r["target"] == n and r["status"] in ("supported", "impossible_in_spec") for r in rows) for n, v in expressibility(sizes).items() if "target" in v}),
        ball_labels_without_a_sphere_shape=sum(r["object"] == "ball" and r["status"] in ("supported", "impossible_in_spec") for r in rows),
    )
    with open(f"{args.out}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    Path(f"{args.out}_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
