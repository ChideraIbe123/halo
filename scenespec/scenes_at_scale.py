"""Scenes at scale: a real use of the model. Build about 6,000 scenes with the adapter, check each one in the
simulator and pack the result as a dataset.

  tasks   every in-scope DROID task label that is not a sentence of the test set, the fresh set, set A or set B,
          filled up to --n with generated items for new objects (scenespec/make_items.py, its own seed)
  pack    one row per scene (task, spec, every check result), the compiled MuJoCo file of every scene that passes,
          as a folder ready for the private dataset repo

The answers come from the eval command with --fast_donors (the adapter, and for names not in the training list the
three fast donors); the checks run on Modal CPU (scenespec/cloud/check_scenes.py).

    python -m scenespec.scenes_at_scale tasks --n 6000 --seed 20261207 --out scenespec/data/scale_tasks_v0.jsonl
    python -m scenespec.scenes_at_scale pack --tasks <tasks> --answers <eval --out files> --checks <checks.json> --out <folder>
"""
import argparse
import collections
import gzip
import json
from pathlib import Path

from scenespec.make_items import generate
from scenespec.tasks.parse import parse

DATA = Path(__file__).parent / "data"
SEALED = ("test_v0.jsonl", "fresh_v0.jsonl", "heldout_v2_set_a.jsonl", "heldout_v2_set_b.jsonl")          # sentences only are read


def step_tasks(args):
    sealed = {json.loads(line)["text"] for file in SEALED for line in (DATA / file).read_text().splitlines() if line.strip()}
    trained = set(json.loads((DATA / "train_names_v3u.json").read_text())["names"])
    rows, left_out = [], collections.Counter()
    for line in (DATA / "droid_tasks_v0.jsonl").read_text().splitlines():
        d = json.loads(line)
        reason = "a sentence of the test set, the fresh set, set A or set B" if d["text"] in sealed else parse(d["text"]).reason
        if reason:
            left_out[reason] += 1
            continue
        rows.append(dict(id=f"droid_{len(rows):05d}", text=d["text"], contract=dict(object=d["object_phrase"], target=d["target_phrase"], relation=d["relation"]), object_name=d["object"], target_name=d["target"],
                         bucket="eval_seen" if d["object"] in trained else "eval_unseen_object", source="DROID task label", episodes=d["episodes"]))
    droid = len(rows)
    items, _, available = generate(args.n - droid, args.seed, unseen_share=1.0, any_list=True)
    rows += [dict(t, source=f"generated, seed {args.seed}") for t in items]
    assert not {r["text"] for r in rows} & sealed
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(dict(tasks=len(rows), droid=droid, generated=len(items), droid_left_out=dict(left_out), name_not_in_training_list=sum(r["bucket"] == "eval_unseen_object" for r in rows),
                          distinct_object_names=len({r["object_name"] for r in rows}), generated_names_available=available["unseen_names_available"])))


def step_pack(args):
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    plain, final, steps = {}, {}, {}
    for file in args.answers.split(","):
        saved = json.loads(Path(file).read_text())
        plain.update({k: v["greedy"] for k, v in saved["outputs"].items()})
        final.update({k: v["greedy"] for k, v in saved["donor_vote"]["donor_vote_outputs"].items()})
    checks = {row["id"]: row for row in json.loads(Path(args.checks).read_text())}
    out = Path(args.out)
    (out / "mjcf").mkdir(parents=True, exist_ok=True)
    rows, count = [], collections.Counter()
    for task in tasks:
        c = {k: v for k, v in checks[task["id"]].items() if k != "id"}
        xml = c.pop("mjcf", None)
        row = dict(id=task["id"], task=task["text"], object=task["contract"]["object"], target=task["contract"]["target"], relation=task["contract"]["relation"], object_name=task["object_name"],
                   name_in_training_list=task["bucket"] == "eval_seen", source=task["source"], spec=final[task["id"]], size_from_donors=final[task["id"]] != plain[task["id"]], **c,
                   mjcf=f"mjcf/{task['id']}.xml.gz" if xml else None)
        if xml:
            (out / row["mjcf"]).write_bytes(gzip.compress(xml.encode(), mtime=0))
        rows.append(row)
        for key in ("stage1", "reference_free_geometry", "stage3", "verified", "stage4"):
            count[key] += row[key] is True
        count["stage4_judged"] += row["stage4"] is not None
    (out / "scenes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = dict(scenes=len(rows), passed=dict(count), by_source={s: dict(scenes=sum(r["source"].startswith(s) for r in rows), verified=sum(r["verified"] for r in rows if r["source"].startswith(s))) for s in ("DROID", "generated")},
                   by_name=dict(training_name=dict(scenes=sum(r["name_in_training_list"] for r in rows), verified=sum(r["verified"] for r in rows if r["name_in_training_list"])),
                                other_name=dict(scenes=sum(not r["name_in_training_list"] for r in rows), verified=sum(r["verified"] for r in rows if not r["name_in_training_list"]))),
                   size_from_donors=sum(r["size_from_donors"] for r in rows), distinct_object_names=len({r["object_name"] for r in rows}))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("tasks", "pack"))
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--tasks")
    ap.add_argument("--answers", help="comma-separated --out files of the eval command")
    ap.add_argument("--checks")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    step_tasks(args) if args.step == "tasks" else step_pack(args)


if __name__ == "__main__":
    main()
