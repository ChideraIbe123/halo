"""Demo v2's stored content, from saved outputs only: the story examples (base Gemma and the entry for the same dev
sentence), the gallery and the real next to sim pair, drawn on Modal CPU under the video v11 rules.

    python -m scenespec.demo.stored_v2 --out <folder> --scale_scenes <scenes.jsonl of the 6,000-scene run>    # writes rows.json (no Modal)
    modal run scenespec/cloud/library_job.py --mode story --out <folder>/rows.json                             # draws them (Modal CPU, costs money)

Rules (written before anything is drawn):
  examples  dev_v0_0005 (the fork into the red bowl), the 4 fit failures of video v11, its already-in-goal task (the
            plush toy) and its broken output (shots_v11.json); then the first 2 dev tasks in the dev set's own order
            (dev_v0 by id, then dev2_v0 by id) where both base Gemma and the entry pass checker stages 1 to 3. Base:
            scenespec/results/hf/o_base.json; entry: scenespec/results/modal/m_m1_dev.json (donor vote). Stages 1 to 3
            are the saved verdicts; the arm runs on CPU.
  gallery   the 6,000-scene run, verified scenes whose scripted arm also does the task, in id order, one per object
            name, only where the object lies in its resting pose (its height is its smallest extent) and the shape
            library has a same-kind variant that fills the box in that pose; the first 24.
  pairs     video v11's real next to sim pairs (shots_v11.json real_next_to_sim).
"""
import argparse
import json
from pathlib import Path

from scenespec.library import shapes
from scenespec.video.select_v7 import BASE_DEV, DATA, ENTRY_DEV, REPO, read, results

HERE = Path(__file__).parent
GALLERY = 24


def dev_order():
    tasks = read(DATA / "dev_v0_plus_dev2_v0.jsonl")
    return sorted([t for t in tasks if t["id"].startswith("dev_v0_")], key=lambda t: t["id"]) + sorted([t for t in tasks if t["id"].startswith("dev2_v0_")], key=lambda t: t["id"])


def examples():
    shots = json.loads((REPO / "scenespec" / "video" / "shots_v11.json").read_text())
    entry, base = json.loads((REPO / ENTRY_DEV).read_text()), json.loads((REPO / BASE_DEV).read_text())
    e_out, e_res = entry["donor_vote"]["donor_vote_outputs"], results(entry["donor_vote"])
    b_out, b_res = base["outputs"], results(base)
    order = dev_order()
    by_id = {t["id"]: t for t in order}
    picked = [(shots["hook"]["id"], "the opening example of video v11")]
    picked += [(r["id"], "fit failure, video v11") for r in shots["worst_fit"]]
    picked += [(shots["already_in_goal"]["id"], "already in the goal, video v11"), (shots["broken"]["id"], "broken output, video v11")]
    both = [t["id"] for t in order if b_res[t["id"]]["passed"] and e_res[t["id"]]["passed"] and b_res[t["id"]]["unsupported"] is None]
    picked += [(i, "both pass: the first 2 such dev tasks in task id order") for i in both[:2]]
    rows = []
    for k, (task_id, why) in enumerate(picked):
        t = by_id[task_id]
        rows.append(dict(id=f"ex{k}", kind="example", why=why, task=t, base=b_out[task_id]["greedy"], entry=e_out[task_id]["greedy"], base_verdict=b_res[task_id], entry_verdict=e_res[task_id],
                         base_source=BASE_DEV, entry_source=f"{ENTRY_DEV} (donor_vote_outputs)"))
    return rows


def gallery(scale_scenes):
    rows, names = [], set()
    for r in (json.loads(line) for line in Path(scale_scenes).read_text().splitlines() if line.strip()):
        if not (r["verified"] and r.get("stage4") is True) or r["object_name"] in names:
            continue
        size = json.loads(r["spec"])["object"]["size_m"]
        if size[2] != min(size) or shapes.resting_row(r["object"], size) is None:
            continue
        names.add(r["object_name"])
        task = dict(text=r["task"], contract=dict(object=r["object"], target=r["target"], relation=r["relation"]), object_name=r["object_name"])
        rows.append(dict(id=r["id"], kind="gallery", task=task, entry=r["spec"], source="the 6,000-scene run (adapter v11 seed 0 with three fast donors)"))
        if len(rows) == GALLERY:
            break
    return rows


def pairs():
    shots = json.loads((REPO / "scenespec" / "video" / "shots_v11.json").read_text())
    return [dict(id=f'ep{p["episode"]:03d}', kind="pair", episode=p["episode"], sentence=p["sentence"], real=p["real"], task=p["task"], entry=p["spec"], scene_id=p["id"]) for p in shots["real_next_to_sim"]["pairs"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale_scenes", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = examples() + gallery(args.scale_scenes) + pairs()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps(dict(examples=[(r["id"], r["task"]["id"], r["task"]["text"], r["why"]) for r in rows if r["kind"] == "example"], gallery=sum(r["kind"] == "gallery" for r in rows),
                          pairs=[r["id"] for r in rows if r["kind"] == "pair"])))


if __name__ == "__main__":
    main()
