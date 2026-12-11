"""Run a suite's scenes in MuJoCo as CPU jobs in a Modal workspace. Nothing is downloaded to this computer.

    modal run scenesuite/cloud.py::run --key marker_in_mug --policies better_s0,better_s1 [--tag main]

A policy is a name on the volume (policies/<name>.npz), a name among the team's weights, or "package.module:name"
(`scenesuite/policies.py`). Library versions and the math library's kernel are pinned, so a rerun gives the same
outcomes on any machine type.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/checkout")
CACHE = "/cache"
PACKAGES = ("mujoco==3.17.0", "numpy==2.5.5", "scipy==1.18.1", "pandas==3.1.2")
# one kernel of the math library on every CPU type, and one thread: a policy network's sums come out the same everywhere
PINS = {"OPENBLAS_CORETYPE": "HASWELL", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
CORES, MEMORY_MIB = 8, 8192
DOLLARS_PER_CONTAINER_SECOND = (
    CORES * 0.0000131 + MEMORY_MIB / 1024 * 0.00000222
)  # Modal's list prices, for the estimate only
TEAM_SKIPPED = [
    "results",
    "data",
    "media",
    "__pycache__",
    "**/__pycache__",
    "multi/data",
    "trial",
    "video",
    "library",
    "demo",
    "tests",
    "**/*.jsonl",
    "**/*.mp4",
    "**/*.png",
]

app = modal.App("scenesuite")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*PACKAGES)
    .env(PINS)
    .add_local_dir(REPO / "scenespec", "/checkout/scenespec", ignore=TEAM_SKIPPED)
    .add_local_dir(
        REPO / "scenesuite",
        "/checkout/scenesuite",
        ignore=["runs", "research", "data", "tests", "validation", "**/__pycache__"],
    )
)
volume = modal.Volume.from_name("sim-cache")


def _policy_reference(name):
    """Where a named policy is inside the container: the volume first, then the team's weights; module names pass."""
    if ":" in name:
        return name
    for folder in (Path(CACHE) / "policies", Path("/checkout/scenespec/policy/weights")):
        if (folder / f"{name}.npz").exists():
            return str(folder / f"{name}.npz")
    raise FileNotFoundError(f"no policy named {name!r} on the volume or among the team's weights")


@app.function(
    image=image, cpu=CORES, memory=MEMORY_MIB, timeout=40 * 60, volumes={CACHE: volume}, max_containers=24, retries=2
)
def run_chunk(
    scenes: list[dict], policies: list[str], more_time: bool = True, reference: bool = True, raw: bool = False
) -> list[dict]:
    sys.path.insert(0, "/checkout")
    from scenesuite import runner  # noqa: PLC0415 - needs mujoco, which only the container has
    from scenesuite.policies import policy_name  # noqa: PLC0415

    start = time.time()
    named = [(policy_name(reference), reference) for reference in map(_policy_reference, policies)]
    jobs = [
        dict(s, menagerie=f"{CACHE}/mujoco_menagerie", policies=named, more_time=more_time, reference=reference)
        for s in scenes
    ]
    with ProcessPoolExecutor(CORES) as pool:
        rows = list(pool.map(runner.run_scene, jobs, chunksize=2))
    seconds = round(time.time() - start, 1)
    cpu = Path("/proc/cpuinfo").read_text()
    machine = (
        ("avx512" if " avx512f" in cpu else "avx2")
        + " "
        + next(
            (line.split(":", 1)[1].strip() for line in cpu.splitlines() if line.startswith("model name")), "unknown"
        )
    )
    return [
        dict(
            json.loads(json.dumps(row if raw else runner.slim(row), default=float)),
            seconds_chunk=seconds,
            machine_chunk=machine,
        )
        for row in rows
    ]


def run_scenes(scenes, policies, chunk=40, more_time=True, reference=True, raw=False):
    """(rows in scene order, container seconds) for scenes lines {"id", "spec", "relation", "sim"}."""
    chunks = [scenes[k : k + chunk] for k in range(0, len(scenes), chunk)]
    parts = list(
        run_chunk.map(chunks, kwargs=dict(policies=policies, more_time=more_time, reference=reference, raw=raw))
    )
    return [row for part in parts for row in part], round(sum(part[0]["seconds_chunk"] for part in parts if part), 1)


@app.local_entrypoint()
def run(
    key: str,
    policies: str,
    tag: str = "main",
    scenes: str = "",
    limit: int = 0,
    chunk: int = 40,
    more_time: bool = True,
    reference: bool = True,
    raw: bool = False,
    undisturbed: bool = False,
):
    """Run the scenes of runs/<key> (or of a scenes file) and write runs/<key>/outcomes_<tag>.json.gz.
    `--no-more-time` skips the second, longer run of a policy that failed; `--no-reference` skips the reference
    controller; `--raw` keeps every field of a row, not only what the analysis reads; `--undisturbed` runs only
    the scenes with no simulator setting changed; `--policies planted` names the planted-weakness policies."""
    sys.path.insert(0, str(REPO))
    from scenesuite import runs  # noqa: PLC0415 - the entry point is loaded from its file, before the repository is on the path

    names = [p for p in policies.split(",") if p]
    if policies == "planted":  # read here, not through scenesuite.planted: the entry point runs without numpy
        recipes = json.loads((REPO / "scenesuite" / "data" / "planted.json").read_text())
        names = recipes["normals"] + [seed for recipe in recipes["recipes"] for seed in recipe["seeds"]]
    lines = runs.read_jsonl(scenes or runs.run_dir(key) / runs.SCENES)[: limit or None]
    lines = [r for r in lines if not undisturbed or set(r.get("sim") or {}) <= {"seed"}]
    lines = [
        dict(
            id=r["id"],
            spec=r["spec"],
            relation=r["relation"] if "relation" in r else r["contract"]["relation"],
            sim=r.get("sim") or {},
        )
        for r in lines
    ]
    began = time.time()
    rows, container_seconds = run_scenes(lines, names, chunk, more_time, reference, raw)
    meta = dict(
        key=key,
        tag=tag,
        policies=names,
        scenes=len(rows),
        settles=sum(bool(r.get("stage3")) for r in rows),
        scripted=sum(bool(r.get("scripted")) for r in rows),
        reference=sum(r.get("reference") is True for r in rows),
        reference_unknown=sum(bool(r.get("stage3")) and r.get("reference") is None for r in rows),
        solved={
            p.rpartition(":")[2]: sum(bool(r.get("policy", {}).get(p.rpartition(":")[2])) for r in rows) for p in names
        },
        more_time=more_time,
        wall_seconds=round(time.time() - began, 1),
        container_seconds=container_seconds,
        estimated_dollars=round(container_seconds * DOLLARS_PER_CONTAINER_SECOND, 2),
        machines=sorted({r.get("machine_chunk", "") for r in rows}),
        packages=list(PACKAGES),
        pins=PINS,
    )
    runs.write_json(runs.run_dir(key) / f"outcomes_{tag}.json.gz", dict(meta=meta, rows=rows), indent=None)
    print(meta)
