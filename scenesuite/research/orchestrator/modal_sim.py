"""Run the team's scripted controller and trained policies on scenes, as CPU jobs in a Modal workspace.

Nothing is downloaded to this computer: the robot model files are fetched inside Modal (by the team's own pinned
bootstrap, every file checked against its SHA-256) into a volume named sim-cache, and MuJoCo is installed in the image
at the version the team pinned. The team's `scenespec` code is copied into the image from the local clone, unchanged.

    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_sim.py::setup
    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_sim.py --scenes <scenes.jsonl> --out <rows.json> [--weights ours,nall_s0] [--limit 20]

A scenes file holds one JSON object per line with "id", "spec" (the scene JSON as text) and "relation" (or a
"contract" that has one). The output is one row per scene: whether the scripted controller solved it, and whether
each policy did.
"""
import json
from pathlib import Path

import modal

REPO = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private") if modal.is_local() else Path("/checkout")
CACHE = "/cache"
POLICIES = ("base_plain", "base_fewshot", "ours", "nall_s0", "nall_s1")          # the weights kept in the team's repo

app = modal.App("orch-sim")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("mujoco==3.17.0", "numpy", "scipy", "pandas")
         .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")          # the team's runner imports its training module, which imports torch
         .add_local_dir(REPO / "scenespec", "/checkout/scenespec",
                        ignore=["results", "data", "media", "__pycache__", "**/__pycache__", "multi/data", "trial", "video", "library", "demo", "tests", "**/*.jsonl", "**/*.mp4", "**/*.png"]))
volume = modal.Volume.from_name("sim-cache", create_if_missing=True)


def menagerie_root():
    return Path(CACHE) / "mujoco_menagerie"


@app.function(image=image, cpu=2, timeout=15 * 60, volumes={CACHE: volume})
def setup() -> dict:
    """Fetch the pinned robot model files into the volume once."""
    import sys      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    import mujoco      # noqa: PLC0415
    from scenespec import bootstrap      # noqa: PLC0415

    manifest = json.loads(bootstrap.MANIFEST.read_text())["menagerie"]
    have = all((menagerie_root() / f["path"]).exists() for f in manifest["files"])
    report = dict(mujoco=mujoco.__version__, already_there=have, commit=manifest["commit"], files=len(manifest["files"]))
    if not have:
        report.update(bootstrap.bootstrap_menagerie(CACHE))
        volume.commit()
    return report


def one_scene(job):
    """Stage 3 (the scene compiles and settles), then the team's own runner for the scripted controller and the policies."""
    import warnings      # noqa: PLC0415

    warnings.filterwarnings("ignore")
    from scenespec.policy import retest      # noqa: PLC0415
    from scenespec.simcheck import check_sim      # noqa: PLC0415
    from scenespec.spec import parse_spec      # noqa: PLC0415

    checks, _ = check_sim(parse_spec(job["spec"]), job["relation"], Path(job["menagerie"]))
    row = dict(id=job["id"], stage3=all(checks.values()), stage3_failed=[name for name, ok in checks.items() if not ok])
    if row["stage3"]:
        row.update(retest.run_one(job))
    return row


@app.function(image=image, cpu=8, memory=8192, timeout=40 * 60, volumes={CACHE: volume}, max_containers=24, retries=0)
def run_chunk(scenes: list[dict], weights: list[str], scripted: bool) -> list[dict]:
    """One chunk of scenes, eight at a time."""
    import sys      # noqa: PLC0415
    import time      # noqa: PLC0415
    from concurrent.futures import ProcessPoolExecutor      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    start = time.time()
    paths = [str(p) if (p := Path(CACHE) / "policies" / f"{name}.npz").exists() else f"/checkout/scenespec/policy/weights/{name}.npz" for name in weights]
    jobs = [dict(id=s["id"], spec=s["spec"], relation=s["relation"], menagerie=str(menagerie_root()), weights=paths, scripted=scripted, teacher=False) for s in scenes]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(one_scene, jobs, chunksize=2))
    seconds = round(time.time() - start, 1)
    return [dict(json.loads(json.dumps(row, default=bool)), seconds_chunk=seconds) for row in rows]


@app.function(image=image, cpu=1, timeout=10 * 60, volumes={CACHE: volume})
def store_policy(name: str, data: bytes, sha256: str) -> dict:
    """Write one policy file into the volume, only if its SHA-256 is the one its config states."""
    import hashlib      # noqa: PLC0415

    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        return dict(name=name, stored=False, reason="the SHA-256 does not match the config")
    folder = Path(CACHE) / "policies"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.npz").write_bytes(data)
    volume.commit()
    return dict(name=name, stored=True, bytes=len(data))


@app.local_entrypoint()
def push_policies(repo: str = "Chidera123/arm-policies-v0"):
    """Pass the two policies of the team's policy repo to the volume. Needs HF_TOKEN in the environment; the token is
    used only here, for the download, and never printed. The files go through memory and are not saved locally."""
    import os      # noqa: PLC0415
    import urllib.request      # noqa: PLC0415

    def fetch(path):
        request = urllib.request.Request(f"https://huggingface.co/datasets/{repo}/resolve/main/policies_v0/{path}",
                                         headers={"Authorization": "Bearer " + os.environ["HF_TOKEN"], "User-Agent": "python-client"})
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()

    for seed in (0, 1):
        config = json.loads(fetch(f"seed{seed}/config.json"))
        print(store_policy.remote(f"better_s{seed}", fetch(f"seed{seed}/policy.npz"), config["sha256"]), "|", config["name"], "|", config["scores"])


@app.local_entrypoint()
def main(scenes: str, out: str, weights: str = ",".join(POLICIES), scripted: bool = True, limit: int = 0, chunk: int = 40):
    rows = [json.loads(line) for line in Path(scenes).read_text().splitlines() if line.strip()]
    rows = rows[: limit or None]
    slim = [dict(id=r["id"], spec=r["spec"], relation=r["relation"] if "relation" in r else r["contract"]["relation"]) for r in rows]
    names = [w for w in weights.split(",") if w]
    chunks = [slim[k: k + chunk] for k in range(0, len(slim), chunk)]
    print(setup.remote())
    results = [row for part in run_chunk.map(chunks, kwargs=dict(weights=names, scripted=scripted)) for row in part]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results) + "\n")
    summary = dict(scenes=len(results), settles=sum(bool(r.get("stage3")) for r in results))
    if scripted:
        summary["scripted"] = sum(bool(r.get("scripted")) for r in results)
    for name in names:
        summary[name] = sum(bool(r.get("policy", {}).get(name)) for r in results)
    summary["cpu_seconds_per_chunk_mean"] = round(sum(r["seconds_chunk"] for r in results) / max(len(results), 1), 1)
    print(json.dumps(summary))
