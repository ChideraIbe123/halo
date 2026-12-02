"""Run the full checker, stage 4 included, on saved answers as parallel CPU jobs on Modal. No model is called.

Every container is the stock Halo image with our checkout copied in; MuJoCo comes from the hash-pinned bootstrap.

    modal run scenespec/cloud/check_cpu.py --tasks scenespec/data/dev_v0.jsonl --jobs <jobs.json> --out-dir scenespec/results          # score methods
    modal run scenespec/cloud/check_cpu.py::verify --tasks scenespec/data/train_v1.jsonl --outputs <teacher outputs> --out <file>        # every answer
"""
import json
from pathlib import Path

import modal

APP_NAME = "scenespec-check-cpu"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SIZES = "scenespec/data/sizes_v3_reviewed.json"
CHUNK = 20
# the module is imported again inside the container, where the checkout sits at /checkout
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/checkout")

app = modal.App(APP_NAME)
image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).add_local_dir(REPO / "scenespec", "/checkout/scenespec", ignore=["results", "__pycache__", "data/*.jsonl", "data/sizes_v1.json"])


def _simulators():
    """(stage 3, stage 4) callables in this container, after the bootstrap."""
    import importlib      # noqa: PLC0415
    import sys      # noqa: PLC0415
    import tempfile      # noqa: PLC0415
    import warnings      # noqa: PLC0415

    sys.path.insert(0, "/checkout")
    warnings.filterwarnings("ignore")
    bootstrap = importlib.import_module("scenespec.bootstrap")
    folder = tempfile.mkdtemp(prefix="scenespec_")
    bootstrap.bootstrap_mujoco(folder)
    menagerie = Path(bootstrap.bootstrap_menagerie(folder)["root"])
    simcheck, controller = importlib.import_module("scenespec.simcheck"), importlib.import_module("scenespec.controller")
    return (lambda spec, relation: simcheck.check_sim(spec, relation, menagerie)), (lambda spec, relation: controller.check_controller(spec, relation, menagerie))


@app.function(image=image, cpu=2, timeout=20 * 60, retries=0, max_containers=60)
def score_chunk(job: dict) -> list[dict]:
    """Rows of scenespec.run_pilot.score_tasks for one chunk of tasks and one method."""
    import importlib      # noqa: PLC0415

    sim, controller = _simulators()
    scorer = importlib.import_module("scenespec.run_pilot")
    sizes = json.loads(Path("/checkout", SIZES).read_text())
    return scorer.score_tasks(job["tasks"], job["method"], sizes, job.get("table"), job.get("generated"), sim, controller)


@app.function(image=image, cpu=2, timeout=20 * 60, retries=0, max_containers=60)
def verify_chunk(job: dict) -> list[dict]:
    """Every answer of every task in the chunk through stages 1 to 4: [{id, answers: [{stage1..stage4, passed, reason}]}]."""
    import importlib      # noqa: PLC0415

    sim, controller = _simulators()
    checker, geometry = importlib.import_module("scenespec.checker"), importlib.import_module("scenespec.geometry")
    sizes = json.loads(Path("/checkout", SIZES).read_text())
    out = []
    for task, texts in job["items"]:
        contract = geometry.Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
        if geometry.unsupported_reason(contract, sizes) is not None:
            out.append(dict(id=task["id"], unsupported=geometry.unsupported_reason(contract, sizes), answers=[]))
            continue
        reports = [checker.check_output(text, contract, sizes, sim=sim, controller=controller) for text in texts]
        out.append(dict(id=task["id"], unsupported=None,
                        answers=[dict(stage1=r["stage1"], stage2=r["stage2"], stage3=r["stage3"], stage4=r["stage4"], passed=r["passed"], reason=r["reason"],
                                      stage4_unsupported=bool(r.get("stage4_unsupported")),
                                      stage4_failed=[k for k, v in (r.get("stage4_checks") or {}).items() if not v]) for r in reports]))
    return out


def _chunks(rows):
    return [rows[k: k + CHUNK] for k in range(0, len(rows), CHUNK)]


@app.local_entrypoint()
def main(tasks: str, jobs: str, out_dir: str):
    """jobs: a JSON list of {"name", "method", "outputs"?, "table"?}; writes <out_dir>/<name>.json for each."""
    import sys      # noqa: PLC0415

    sys.path.insert(0, str(REPO))
    from scenespec.run_pilot import summarize      # noqa: PLC0415 - the checkout is on the path only on the local side

    rows = [json.loads(line) for line in Path(tasks).read_text().splitlines() if line.strip()]
    work, index = [], []
    for job in json.loads(Path(jobs).read_text()):
        generated = json.loads(Path(job["outputs"]).read_text())["outputs"] if job.get("outputs") else None
        table = json.loads(Path(job["table"]).read_text()) if job.get("table") else None
        for chunk in _chunks(rows):
            work.append(dict(tasks=chunk, method=job["method"], table=table, generated={t["id"]: generated[t["id"]] for t in chunk} if generated else None))
            index.append(job["name"])
    results = {}
    for name, chunk_rows in zip(index, score_chunk.map(work, order_outputs=True)):
        results.setdefault(name, []).extend(chunk_rows)
    for job in json.loads(Path(jobs).read_text()):
        summary = summarize(results[job["name"]], job["method"], "bootstrapped mujoco on Modal CPU", True)
        Path(out_dir, f"{job['name']}.json").write_text(json.dumps(dict(summary=summary, results=results[job["name"]]), indent=1) + "\n")
        print(job["name"], summary["rates"]["all"], "| stage 4:", summary["stage4"]["rates"]["all"])


@app.local_entrypoint()
def verify(tasks: str, outputs: str, out: str):
    generated = {}
    for file in outputs.split(","):            # several output files of one proposer, for example the parts of a split run
        generated.update(json.loads(Path(file).read_text())["outputs"])
    rows = [json.loads(line) for line in Path(tasks).read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row["id"] in generated]
    work = [dict(items=[(t, [generated[t["id"]]["greedy"], *generated[t["id"]]["sampled"]]) for t in chunk]) for chunk in _chunks(rows)]
    merged = [row for chunk in verify_chunk.map(work, order_outputs=True) for row in chunk]
    Path(out).write_text(json.dumps(merged) + "\n")
    answers = [a for row in merged for a in row["answers"]]
    print(json.dumps(dict(tasks=len(merged), answers=len(answers), **{f"stage{k}": sum(a[f"stage{k}"] is True for a in answers) for k in (1, 2, 3, 4)},
                          tasks_with_a_stage4_pass=sum(any(a["stage4"] is True for a in row["answers"]) for row in merged))))
