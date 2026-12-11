"""Run suites whose scenes carry simulator settings, as CPU jobs in a Modal workspace.

The same pinned MuJoCo and robot files as modal_sim.py (volume sim-cache); the team's `scenespec` code unchanged;
`sim_runner.py` applies each scene's settings. Nothing is downloaded to this computer.

    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_sim_v4.py::main --scenes <scenes.jsonl> --out <rows.json>
    MODAL_PROFILE=sumanthk123 modal run orchestrator/modal_sim_v4.py::probe --out <rows.json> [--n 100]

A scenes line: {"id", "spec", "relation" (or a "contract" with one), "sim": {...} (optional)}. The file keeps its
name from the fourth suite format; later suites use the same scenes lines and the same runner.
"""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent if modal.is_local() else Path("/checkout")
REPO = Path("/Users/sumanthkalluru/Coding/white-circle/halo-private") if modal.is_local() else Path("/checkout")
CACHE = "/cache"

app = modal.App("orch-sim-v4")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("mujoco==3.17.0", "numpy", "scipy", "pandas")
         .add_local_dir(REPO / "scenespec", "/checkout/scenespec",
                        ignore=["results", "data", "media", "__pycache__", "**/__pycache__", "multi/data", "trial", "video", "library", "demo", "tests", "**/*.jsonl", "**/*.mp4", "**/*.png"])
         .add_local_file(HERE / "sim_runner.py", "/checkout/sim_runner.py"))
volume = modal.Volume.from_name("sim-cache")

PROBE = [("normal", {}), ("reading noise 5 mm", {"obs_noise_m": 0.005}), ("reading noise 2 cm", {"obs_noise_m": 0.02}), ("reading offset 2 cm", {"obs_bias_m": 0.02, "obs_bias_deg": 45}),
         ("half the readings stale", {"obs_dropout": 0.5}), ("readings 5 frames late", {"obs_delay_frames": 5}), ("command noise 1 cm", {"action_noise_m": 0.01}),
         ("commands 3 frames late", {"action_delay_frames": 3}), ("calibration off by 1 cm", {"calibration_offset_m": 0.01, "calibration_deg": 135}), ("calibration off by 2 cm", {"calibration_offset_m": 0.02, "calibration_deg": 135}),
         ("table 5 times more slippery", {"friction_table_scale": 0.2}), ("fingers 5 times more slippery", {"friction_finger_scale": 0.2}),
         ("object 2 times heavier", {"object_mass_scale": 2.0}), ("object 5 times heavier", {"object_mass_scale": 5.0}), ("grip at one fifth force", {"grip_force_scale": 0.2}),
         ("object knocked 1 cm", {"nudge_slide_m": 0.01, "nudge_deg": 90, "nudge_frame": 6}), ("object knocked 5 cm", {"nudge_slide_m": 0.05, "nudge_deg": 90, "nudge_frame": 6})]


@app.function(image=image, cpu=8, memory=8192, timeout=40 * 60, volumes={CACHE: volume}, max_containers=24, retries=2)
def run_chunk(scenes: list[dict], weights: list[str], more_time: bool = True, reference: bool = True) -> list[dict]:
    import sys      # noqa: PLC0415
    import time      # noqa: PLC0415
    from concurrent.futures import ProcessPoolExecutor      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    import sim_runner      # noqa: PLC0415

    start = time.time()
    paths = [str(p) if (p := Path(CACHE) / "policies" / f"{name}.npz").exists() else f"/checkout/scenespec/policy/weights/{name}.npz" for name in weights]
    jobs = [dict(s, menagerie=f"{CACHE}/mujoco_menagerie", weights=paths, more_time=more_time, reference=reference) for s in scenes]
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(sim_runner.run_scene, jobs, chunksize=2))
    seconds = round(time.time() - start, 1)
    return [dict(json.loads(json.dumps(row, default=float)), seconds_chunk=seconds) for row in rows]


def read_scenes(path, limit=0):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()][: limit or None]
    return [dict(id=r["id"], spec=r["spec"], relation=r["relation"] if "relation" in r else r["contract"]["relation"], sim=r.get("sim") or {}) for r in rows]


def run_all(scenes, names, chunk, more_time=True, reference=True):
    chunks = [scenes[k: k + chunk] for k in range(0, len(scenes), chunk)]
    return [row for part in run_chunk.map(chunks, kwargs=dict(weights=names, more_time=more_time, reference=reference)) for row in part]


@app.local_entrypoint()
def main(scenes: str, out: str, weights: str = "better_s0,better_s1", limit: int = 0, chunk: int = 40, more_time: bool = True, reference: bool = True):
    """`--no-more-time` skips the second, longer run of a policy that failed; `--no-reference` skips the reference controller."""
    names = [w for w in weights.split(",") if w]
    results = run_all(read_scenes(scenes, limit), names, chunk, more_time, reference)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results) + "\n")
    summary = dict(scenes=len(results), settles=sum(bool(r.get("stage3")) for r in results), scripted=sum(bool(r.get("scripted")) for r in results),
                   reference=sum(r.get("reference") is True for r in results), reference_unknown=sum(r.get("stage3") and r.get("reference") is None for r in results))
    for name in names:
        summary[name] = sum(bool(r.get("policy", {}).get(name)) for r in results)
    print(json.dumps(summary))


@app.local_entrypoint()
def probe(out: str, n: int = 100, weights: str = "better_s0,better_s1", chunk: int = 40,
          scenes: str = "/Users/sumanthkalluru/Coding/white-circle/halo-private/scenespec/policy/neutral2_v0.jsonl"):
    """Each setting on its own, on the first n scenes of the team's second neutral test: does it have an effect?"""
    names = [w for w in weights.split(",") if w]
    base = read_scenes(scenes, n)
    jobs = [dict(s, id=f"{s['id']}|{label}", sim=dict(sim, seed=k)) for label, sim in PROBE for k, s in enumerate(base)]
    results = run_all(jobs, names, chunk)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(results) + "\n")
    by = {}
    for r in results:
        by.setdefault(r["id"].split("|")[1], []).append(r)
    solvable = {r["id"].split("|")[0] for r in by["normal"] if r.get("scripted")}
    print(f"scenes {n}, solved by the scripted controller under normal settings: {len(solvable)}; applied on scene 0: {by['normal'][0].get('applied')}")
    for label, _ in PROBE:
        rows = [r for r in by[label] if r["id"].split("|")[0] in solvable]
        wins = sum(bool(r.get("policy", {}).get(p)) for r in rows for p in names)
        print(f"{label:32} settles {sum(bool(r.get('stage3')) for r in rows):3} | scripted {sum(bool(r.get('scripted')) for r in rows):3} | policies {100 * wins / (len(rows) * len(names)):5.1f}%")
