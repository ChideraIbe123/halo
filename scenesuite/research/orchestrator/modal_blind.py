"""Blind test of the suites, Modal side: record a training pile with the team's own layout sampler and scripted
controller, and train policies on it with the team's own training code, each with some of the scenes left out.

    HF_TOKEN=... MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_blind.py::pile
    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_blind.py::table --out orchestrator/results/blind_v5_pile.json
    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_blind.py::train --jobs orchestrator/results/blind_v5_holes.json

The scenes are the team's training split of the scenes the tuned Gemma model wrote; they are read from the team's
private dataset into memory and passed to Modal, never saved on this computer. Only numbers come back (`table`): each
recorded scene's id and the quantities a policy reads at the start. Recordings and weights stay in the volume.
"""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path("/checkout")
REPO = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private") if modal.is_local() else Path("/checkout")
CACHE, PILE, PART = "/cache", "pile_blind_v5", 150

app = modal.App("orch-blind")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("mujoco==3.17.0", "numpy", "scipy", "pandas")
         .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
         .add_local_dir(REPO / "scenespec", "/checkout/scenespec",
                        ignore=["results", "data", "media", "__pycache__", "**/__pycache__", "multi/data", "trial", "video", "library", "demo", "tests", "**/*.jsonl", "**/*.mp4", "**/*.png"])
         .add_local_file(HERE / "scene_quantities.py", "/checkout/scene_quantities.py"))
volume = modal.Volume.from_name("sim-cache")


@app.function(image=image, cpu=8, memory=8192, timeout=40 * 60, volumes={CACHE: volume}, max_containers=24)
def record_part(index: int, scenes: list[dict]) -> dict:
    """The team's pile builder on one part: layouts redrawn, the scripted arm recorded where it succeeds."""
    sys.path.insert(0, "/checkout")
    from scenespec.policy.layout import build_pile      # noqa: PLC0415

    summary = build_pile(scenes, f"{CACHE}/{PILE}/part_{index:03d}", f"{CACHE}/mujoco_menagerie")
    volume.commit()
    return dict(part=index, **summary)


@app.function(image=image, cpu=2, timeout=10 * 60, volumes={CACHE: volume})
def recorded_table() -> dict:
    """{scene id: {quantity: value}} for every scene with a recording; numbers only."""
    sys.path.insert(0, "/checkout")
    from scene_quantities import quantities      # noqa: PLC0415

    volume.reload()
    out = {}
    for part in sorted(Path(f"{CACHE}/{PILE}").glob("part_*")):
        for line in (part / "scenes.jsonl").read_text().splitlines():
            row = json.loads(line) if line.strip() else None
            if row and row["arm"]:
                out[row["id"]] = dict(quantities(row["spec"]), relation=row["relation"])
    return out


@app.function(image=image, cpu=8, memory=16384, timeout=60 * 60, volumes={CACHE: volume}, max_containers=12)
def train_policy(job: dict) -> dict:
    """The team's behaviour cloning on every recorded scene except job["drop"]; weights go to the volume's policy folder."""
    import time      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    import numpy as np      # noqa: PLC0415
    import torch      # noqa: PLC0415
    from scenespec.policy.train import load, train      # noqa: PLC0415

    volume.reload()
    data = {}
    for part in sorted(Path(f"{CACHE}/{PILE}").glob("part_*")):
        data.update(load(part)[0])
    drop = set(job["drop"])
    ids = sorted(i for i in data if i not in drop)
    states, actions = np.concatenate([data[i][0] for i in ids]), np.concatenate([data[i][1] for i in ids])
    torch.set_num_threads(8)
    start = time.time()
    weights, loss = train(states, actions, job["seed"], "cpu")
    folder = Path(CACHE) / "policies"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{job['name']}.npz", **weights)
    volume.commit()
    return dict(name=job["name"], seed=job["seed"], recorded=len(data), scenes=len(ids), left_out=len(data) - len(ids), pairs=int(len(states)),
                seconds=round(time.time() - start, 1), last_batch_loss=round(loss, 5))


@app.local_entrypoint()
def pile():
    """Needs HF_TOKEN in the environment; it goes only to huggingface.co and is never printed."""
    sys.path.insert(0, str(HERE))
    import library_v4      # noqa: PLC0415

    train_ids = set(json.loads((REPO / "scenespec" / "policy" / "split_v0.json").read_text())["train"])
    rows = [json.loads(line) for line in library_v4.fetch_lines()]
    scenes = [dict(id=r["id"], spec=r["spec"], relation=r["relation"]) for r in rows if r.get("id") in train_ids and r.get("verified") is True and not r.get("failed")]
    print(f"scenes in the file {len(rows)}, in the team's training split and verified {len(scenes)}")
    parts = [scenes[k: k + PART] for k in range(0, len(scenes), PART)]
    done = list(record_part.starmap(enumerate(parts)))
    total = lambda key: sum(d[key] for d in done)  # noqa: E731
    print(json.dumps(dict(parts=len(done), scenes=total("scenes"), kept=total("kept"), scripted_arm_succeeded=total("scripted_arm_succeeded"), pairs=total("pairs"))))


@app.local_entrypoint()
def table(out: str):
    got = recorded_table.remote()
    Path(out).write_text(json.dumps(got) + "\n")
    print(f"recorded scenes {len(got)}")


@app.local_entrypoint()
def train(jobs: str):
    todo = json.loads(Path(jobs).read_text())["jobs"]
    for report in train_policy.map(todo):
        print(json.dumps(report))
