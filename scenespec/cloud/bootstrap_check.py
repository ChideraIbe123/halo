"""Does the full checker run inside the stock Halo image with no install step? One Modal CPU container on the
unmodified image: bootstrap MuJoCo from PyPI wheels, fetch the Menagerie models, run stages 1 to 3 on one scene.

    modal run scenespec/cloud/bootstrap_check.py
"""
import json
from pathlib import Path

import modal

RUN_NAME = "mujoco-bootstrap-check-v0"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# the module is imported again inside the container, where the checkout sits at /checkout
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/checkout")

app = modal.App(RUN_NAME)
# the stock image, plus our checkout's code copied in (no pip, no apt): what a clean checkout on that image has
image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).add_local_dir(REPO / "scenespec", "/checkout/scenespec", ignore=["results", "__pycache__", "data/droid_tasks_v0.jsonl", "data/unsupported_v0.jsonl", "data/sizes_v1.json"])

SCENE = {"version": 0, "object": {"shape": "box", "size_m": [0.07, 0.04, 0.05], "xy_m": [0.52, -0.02], "yaw_rad": 0.5},
         "target": {"kind": "container", "footprint": "round", "half_m": 0.06, "height_m": 0.08, "xy_m": [0.50, 0.20]}}
SIZES = {"objects": {"toy": {"low": [0.03, 0.03, 0.05], "high": [0.06, 0.08, 0.10]}}, "targets": {"pot": {"half_m": [0.05, 0.12], "height_m": [0.06, 0.12]}}}


@app.function(image=image, cpu=2, timeout=5 * 60, retries=0)
def check() -> dict:
    import importlib      # noqa: PLC0415
    import platform      # noqa: PLC0415
    import sys      # noqa: PLC0415
    import tempfile      # noqa: PLC0415
    import time      # noqa: PLC0415
    import traceback      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    report = dict(python=sys.version.split()[0], platform=platform.platform(), preinstalled={})
    for name in ("numpy", "mujoco", "absl", "etils", "glfw", "OpenGL", "websockets", "scipy"):
        try:
            report["preinstalled"][name] = getattr(importlib.import_module(name), "__version__", "yes")
        except ImportError:
            report["preinstalled"][name] = None
    try:
        from scenespec.bootstrap import bootstrap_menagerie, bootstrap_mujoco      # noqa: PLC0415
        from scenespec.checker import check_output      # noqa: PLC0415
        from scenespec.geometry import Contract      # noqa: PLC0415

        folder = tempfile.mkdtemp(prefix="scenespec_")
        report["mujoco"] = bootstrap_mujoco(folder)
        report["menagerie"] = bootstrap_menagerie(folder)
        simcheck = importlib.import_module("scenespec.simcheck")
        start = time.time()
        contract = Contract(object="toy", target="pot", relation="in", object_name="toy", target_name="pot")
        result = check_output(json.dumps(SCENE), contract, SIZES, sim=lambda spec, relation: simcheck.check_sim(spec, relation, Path(report["menagerie"]["root"])))
        report["checker"] = dict(seconds=round(time.time() - start, 2), **{k: result[k] for k in ("stage1", "stage2", "stage3", "passed", "reason", "checks")})
        report["works"] = bool(result["passed"])
    except Exception as error:      # the whole point is to report what is missing
        report["works"] = False
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()[-3000:]
    return report


@app.function(image=image, cpu=2, timeout=5 * 60, retries=0)
def score() -> dict:
    """The scorer itself, end to end with --bootstrap_mujoco, as one command in a clean interpreter."""
    import subprocess      # noqa: PLC0415
    import time      # noqa: PLC0415

    start = time.time()
    run = subprocess.run(["python", "-m", "scenespec.run_pilot", "--tasks", "scenespec/data/pilot_v0.jsonl", "--sizes", "scenespec/data/sizes_pilot_v0.json",
                          "--method", "template", "--bootstrap_mujoco", "--out", "/tmp/scenespec_out/pilot_template.json"], cwd="/checkout", capture_output=True, text=True)
    summary = json.loads(Path("/tmp/scenespec_out/pilot_template.json").read_text())["summary"] if run.returncode == 0 else None
    return dict(returncode=run.returncode, seconds=round(time.time() - start, 1), summary=summary, stderr=run.stderr[-2000:])


@app.local_entrypoint()
def main(out: str = "scenespec/results/mujoco_bootstrap_check_v0.json", deadline_s: int = 180):
    # spawn and wait with a deadline: a container that cannot start would otherwise be restarted for as long as we wait
    calls = dict(parts=check.spawn(), scorer=score.spawn())
    report = {name: call.get(timeout=deadline_s) for name, call in calls.items()}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
