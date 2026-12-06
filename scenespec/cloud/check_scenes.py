"""Check written scenes on parallel Modal CPU containers, with no size reference: stage 1 (strict JSON and bounds),
the stage 2 checks that need no size reference, stage 3 (the scene compiles and settles in MuJoCo) and, for a scene
that passes those, stage 4 (the fixed controller does the task). A passing scene's compiled MuJoCo file is returned.

    modal run scenespec/cloud/check_scenes.py --tasks <tasks.jsonl> --answers <eval --out files, comma separated> --out <checks.json>
"""
import json
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CHUNK = 25
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/checkout")

app = modal.App("cpu-check")
image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).add_local_dir(REPO / "scenespec", "/checkout/scenespec", ignore=["results", "media", "__pycache__", "data/*.jsonl", "data/*.json", "data/*.csv"])


def check_one(task, text, menagerie):
    """One scene's row: every check by name, and the compiled scene as MJCF text when stages 1 to 3 pass."""
    from scenespec.compile import build_scene_spec      # noqa: PLC0415 - mujoco exists only after the bootstrap
    from scenespec.controller import check_controller      # noqa: PLC0415
    from scenespec.geometry import STAGE4_UNSUPPORTED_OBJECTS, Contract, check_geometry      # noqa: PLC0415
    from scenespec.simcheck import check_sim      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415
    from scenespec.vote import SIZE_CHECKS      # noqa: PLC0415

    row = dict(id=task["id"], stage1=False, reference_free_geometry=None, stage3=None, verified=False, stage4=None, failed=[])
    try:
        spec = parse_spec(text or "")
    except SpecError as error:
        row["failed"] = [f"stage1:{error.reason}"]
        return row
    row["stage1"] = True
    contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
    geometry = {k: v for k, v in check_geometry(spec, contract, {"objects": {}, "targets": {}}).items() if k not in SIZE_CHECKS}
    row["reference_free_geometry"] = all(v is True for v in geometry.values())
    checks, _ = check_sim(spec, contract.relation, menagerie)
    row["stage3"] = all(checks.values())
    row["failed"] = [k for k, v in {**geometry, **checks}.items() if v is not True]
    row["verified"] = row["reference_free_geometry"] and row["stage3"]
    if row["verified"]:
        scene = build_scene_spec(spec, menagerie)
        scene.compile()
        row["mjcf"] = scene.to_xml()
        if contract.object_name not in STAGE4_UNSUPPORTED_OBJECTS:
            checks4, _ = check_controller(spec, contract.relation, menagerie)
            row["stage4"], row["stage4_failed"] = all(checks4.values()), [k for k, v in checks4.items() if not v]
    return row


@app.function(image=image, cpu=2, timeout=30 * 60, retries=1, max_containers=60)
def check_chunk(items: list) -> list[dict]:
    import importlib      # noqa: PLC0415
    import sys      # noqa: PLC0415
    import tempfile      # noqa: PLC0415
    import warnings      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    warnings.filterwarnings("ignore")
    bootstrap = importlib.import_module("scenespec.bootstrap")
    folder = tempfile.mkdtemp(prefix="check_")
    bootstrap.bootstrap_mujoco(folder)
    menagerie = Path(bootstrap.bootstrap_menagerie(folder)["root"])
    return [importlib.import_module("scenespec.cloud.check_scenes").check_one(task, text, menagerie) for task, text in items]


@app.local_entrypoint()
def main(tasks: str, answers: str, out: str):
    final = {}
    for file in answers.split(","):
        final.update({k: v["greedy"] for k, v in json.loads(Path(file).read_text())["donor_vote"]["donor_vote_outputs"].items()})
    rows = [json.loads(line) for line in Path(tasks).read_text().splitlines() if line.strip()]
    items = [(task, final[task["id"]]) for task in rows]
    merged = [row for chunk in check_chunk.map([items[k: k + CHUNK] for k in range(0, len(items), CHUNK)], order_outputs=True) for row in chunk]
    Path(out).write_text(json.dumps(merged) + "\n")
    print(json.dumps(dict(scenes=len(merged), **{k: sum(r[k] is True for r in merged) for k in ("stage1", "reference_free_geometry", "stage3", "verified", "stage4")}, stage4_judged=sum(r["stage4"] is not None for r in merged))))
