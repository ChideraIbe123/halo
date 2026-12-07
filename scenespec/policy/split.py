"""The split of the policy test, by object name (DECISIONS.md, 2026-12-07). No simulator, no model.

Scenes: scale-run scenes whose stage 4 passed (the scripted controller did the task). Order everywhere is a hash.
  test one   500 scenes whose object names are in no training scene: names are walked in hash order, a name with
             more than 5 scenes is skipped (it stays a training name), until 500 scenes are reached; scenes of the
             last name beyond 500 are dropped from every set.
  test two   300 scenes with training names in new layouts: scenes in hash order whose name keeps at least one
             training scene and whose scene spec is not the spec of any training scene.
  training   every other scene. The subsets of 50, 200 and 1,000 are the first scenes in hash order (nested).
  validation 100 training scenes outside the 1,000 subset (the next in hash order), for checking the pipeline.

    python -m scenespec.policy.split --scenes <scale run scenes.jsonl> --out scenespec/policy/split_v0.json
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

TEST_ONE, TEST_TWO, SMALL_NAME, SUBSETS, VALIDATION = 500, 300, 5, (50, 200, 1000), 100


def order(key):
    return hashlib.sha256(f"policy_v0:{key}".encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.scenes).read_text().splitlines() if line.strip()]
    judged = [r for r in rows if r["stage4"] is not None]
    scenes = sorted((r for r in rows if r["stage4"] is True), key=lambda r: order(r["id"]))
    by_name = collections.defaultdict(list)
    for r in scenes:
        by_name[r["object_name"]].append(r)
    one, one_names, dropped = [], set(), []
    for name in sorted(by_name, key=order):
        if len(one) >= TEST_ONE:
            break
        if len(by_name[name]) > SMALL_NAME:
            continue
        one_names.add(name)
        take = by_name[name][: TEST_ONE - len(one)]
        one += take
        dropped += by_name[name][len(take):]
    rest = [r for r in scenes if r["object_name"] not in one_names]
    left, specs, two = collections.Counter(r["object_name"] for r in rest), collections.Counter(r["spec"] for r in rest), []
    for r in rest:
        if len(two) < TEST_TWO and left[r["object_name"]] > 1 and specs[r["spec"]] == 1:
            two.append(r)
            left[r["object_name"]] -= 1
    two_ids = {r["id"] for r in two}
    train = [r for r in rest if r["id"] not in two_ids]
    train_specs = {r["spec"] for r in train}
    assert not {r["object_name"] for r in train} & one_names and all(r["spec"] not in train_specs for r in two) and {r["object_name"] for r in two} <= {r["object_name"] for r in train}
    ids = lambda rs: [r["id"] for r in rs]      # noqa: E731
    share = lambda rs: dict(judged=len(rs), passed=sum(r["stage4"] is True for r in rs))      # noqa: E731
    out = dict(note="Policy test split by object name; scale-run scenes whose stage 4 passed. Hash order (sha256 of 'policy_v0:' + id or name).",
               scenes_with_stage4_passed=len(scenes), test_one=ids(one), test_two=ids(two), train=ids(train), validation=ids(train[SUBSETS[-1]: SUBSETS[-1] + VALIDATION]), dropped=ids(dropped),
               subsets={str(n): n for n in SUBSETS}, counts=dict(test_one=len(one), test_one_names=len(one_names), test_two=len(two), test_two_names=len({r["object_name"] for r in two}), train=len(train),
                                                               train_names=len({r["object_name"] for r in train}), dropped=len(dropped)),
               scripted_controller_without_the_stage4_filter=dict(test_one_names=share([r for r in judged if r["object_name"] in one_names]), training_names=share([r for r in judged if r["object_name"] not in one_names])),
               relation=dict(test_one=dict(collections.Counter(r["relation"] for r in one)), test_two=dict(collections.Counter(r["relation"] for r in two)), train=dict(collections.Counter(r["relation"] for r in train))))
    Path(args.out).write_text(json.dumps(out) + "\n")
    print(json.dumps({k: out[k] for k in ("counts", "scripted_controller_without_the_stage4_filter", "relation")}))


if __name__ == "__main__":
    main()
