"""Policy test on parallel Modal CPU containers (an extension; nothing here is part of the judged entry).

  record   replay the scripted controller in each scene and return every control frame (scenespec/policy/env.py)
  test     run trained policies closed loop in each scene and return the stage 4 checks

    modal run scenespec/cloud/policy_job.py --mode record --scenes <scenes.jsonl> --split scenespec/policy/split_v0.json --sets train,test_one,test_two --out <folder for the recordings>
    modal run scenespec/cloud/policy_job.py --mode test --scenes <scenes.jsonl> --split scenespec/policy/split_v0.json --sets validation --weights <a.npz,b.npz> --out <results.json>
"""
import io
import json
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CHUNK = 60
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/checkout")

app = modal.App("cpu-job")
image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).add_local_dir(REPO / "scenespec", "/checkout/scenespec", ignore=["results", "media", "__pycache__", "data/*.jsonl", "data/*.json", "data/*.csv", "demo", "trial"])


def setup():
    import importlib      # noqa: PLC0415
    import sys      # noqa: PLC0415
    import tempfile      # noqa: PLC0415
    import warnings      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    warnings.filterwarnings("ignore")
    bootstrap = importlib.import_module("scenespec.bootstrap")
    folder = tempfile.mkdtemp(prefix="policy_")
    bootstrap.bootstrap_mujoco(folder)
    return Path(bootstrap.bootstrap_menagerie(folder)["root"]), importlib.import_module("scenespec.policy.env"), importlib.import_module("scenespec.compile"), importlib.import_module("scenespec.spec")


@app.function(image=image, cpu=2, timeout=30 * 60, retries=1, max_containers=40)
def record_chunk(items: list) -> bytes:
    import numpy as np      # noqa: PLC0415

    menagerie, env, compiler, spec_module = setup()
    ids, ok, states, actions = [], [], [], []
    for scene_id, text, relation in items:
        spec = spec_module.parse_spec(text)
        checks, s, a = env.record(compiler.build_scene(spec, menagerie), spec, relation)
        ids.append(scene_id)
        ok.append(all(checks.values()))
        states.append(s if s is not None else np.zeros((0, env.STATE), np.float32))
        actions.append(a if a is not None else np.zeros((0, env.ACTION), np.float32))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, ids=np.array(ids), ok=np.array(ok), lengths=np.array([len(s) for s in states]), states=np.concatenate(states), actions=np.concatenate(actions))
    return buffer.getvalue()


@app.function(image=image, cpu=2, timeout=30 * 60, retries=1, max_containers=40)
def test_chunk(items: list, weights: dict) -> list:
    import numpy as np      # noqa: PLC0415

    menagerie, env, compiler, spec_module = setup()
    policies = {name: env.Mlp(dict(np.load(io.BytesIO(blob)))) for name, blob in weights.items()}
    rows = []
    for scene_id, text, relation in items:
        spec = spec_module.parse_spec(text)
        model = compiler.build_scene(spec, menagerie)
        for name, policy in policies.items():
            checks, measured = env.run_policy(model, spec, relation, policy)
            rows.append(dict(id=scene_id, policy=name, success=all(checks.values()), failed=[k for k, v in checks.items() if not v], **measured))
    return rows


@app.local_entrypoint()
def main(mode: str, scenes: str, split: str, sets: str, out: str, weights: str = ""):
    by_id = {r["id"]: r for r in (json.loads(line) for line in Path(scenes).read_text().splitlines() if line.strip())}
    parts = json.loads(Path(split).read_text())
    wanted = [(i, name) for name in sets.split(",") for i in parts[name]]
    items = [(i, by_id[i]["spec"], by_id[i]["relation"]) for i, _ in wanted]
    chunks = [items[k: k + CHUNK] for k in range(0, len(items), CHUNK)]
    if mode == "record":
        folder = Path(out)          # one .npz per chunk; scenespec/policy/train.py merges them (no numpy is needed on this side)
        folder.mkdir(parents=True, exist_ok=True)
        for k, blob in enumerate(record_chunk.map(chunks, order_outputs=True)):
            (folder / f"chunk_{k:04d}.npz").write_bytes(blob)
        (folder / "sets.json").write_text(json.dumps(dict(wanted)) + "\n")
        print(json.dumps(dict(scenes=len(wanted), chunks=len(chunks), by_set={name: sum(n == name for _, n in wanted) for name in sets.split(",")})))
    else:
        blobs = {Path(w).stem: Path(w).read_bytes() for w in weights.split(",")}
        rows = [row for chunk in test_chunk.map(chunks, kwargs=dict(weights=blobs), order_outputs=True) for row in chunk]
        set_of = dict(wanted)
        for row in rows:
            row["set"] = set_of[row["id"]]
        Path(out).write_text(json.dumps(rows) + "\n")
        table = {}
        for row in rows:
            cell = table.setdefault(f'{row["policy"]} | {row["set"]}', [0, 0])
            cell[0] += row["success"]
            cell[1] += 1
        print(json.dumps(table))
