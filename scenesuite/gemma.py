"""Write the scene of a new task sentence with the team's tuned Gemma model, live, on one Modal GPU in the Halo image.

The model, the adapter trained with Halo, the prompt, the donor vote and the checker are the entry's own
(`scenespec/demo/pipeline.py`); this module runs them for the sentences given and saves each checked answer as a task
file a suite can be planned from. Base Gemma's answer to the same sentence is checked beside it.

    HF_TOKEN=... modal run scenesuite/gemma.py::download          # CPU: the weights into the volume, once
    HF_TOKEN=... modal run scenesuite/gemma.py::write --sentences "put the sponge in the basket|put the candle on the tray"

The token is read from the environment, handed to the workspace as a secret of this run only, and never printed.
"""

import ast
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/checkout")
CACHE = "/cache"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # the image the entry's own inference runs in
GPU = "A100-80GB"  # the model peaks at 54 GB; the team's demo runs on the same card
DOLLARS_PER_GPU_SECOND = 2.69 / 3600  # Modal's list price for that card, for the estimate only
DEMO = "scenespec/cloud/demo_web.py"


def never_shipped():
    """The team's own list of files that never go into a deployed image (sealed test sets among them), read from
    its demo without importing it, as patterns that match at any depth."""
    source = (REPO / DEMO).read_text()
    names = next(
        ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "NEVER"
    )
    return [f"**/{name}" for name in names] + [
        "media",
        "multi/data",
        "**/*sizes_v3_test*",
        "**/t1_*",
        "**/*.mp4",
        "**/*.png",
    ]


def run_key(task):
    """The name of the run a live task is filed under: object, relation, target and a mark of the sentence."""
    c = task["contract"]
    words = "_".join(
        [
            c["object_name"],
            c["relation"],
            c["target_name"],
            "live",
            hashlib.sha256(task["text"].encode()).hexdigest()[:4],
        ]
    )
    return re.sub(r"[^a-z0-9_]+", "_", words.lower()).strip("_")


app = modal.App("scenesuite-gemma")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install 'mujoco==3.17.0'")
    .env({"HF_HOME": f"{CACHE}/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/checkout"})
    .add_local_dir(REPO / "scenespec", "/checkout/scenespec", ignore=never_shipped() if modal.is_local() else [])
)
volume = modal.Volume.from_name("sim-cache")
token = modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})


@app.function(image=image, cpu=4, memory=8192, volumes={CACHE: volume}, secrets=[token], timeout=90 * 60)
def fetch() -> dict:
    """The base model at the entry's pinned revision and the entry's adapter, into the volume."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - the Halo image has it, this computer need not

    from scenespec.demo.pipeline import ADAPTER  # noqa: PLC0415
    from scenespec.eval import MODEL, REVISION  # noqa: PLC0415

    start = time.time()
    folders = [Path(snapshot_download(MODEL, revision=REVISION)), Path(snapshot_download(ADAPTER))]
    volume.commit()
    size = sum(f.stat().st_size for folder in folders for f in folder.rglob("*") if f.is_file())
    return dict(
        model=MODEL,
        revision=REVISION,
        adapter=ADAPTER,
        gigabytes=round(size / 1e9, 1),
        seconds=round(time.time() - start),
    )


@app.cls(
    image=image,
    gpu=GPU,
    volumes={CACHE: volume},
    secrets=[token],
    max_containers=1,
    scaledown_window=20,
    timeout=20 * 60,
    startup_timeout=25 * 60,
)
class Writer:
    @modal.enter()
    def load(self):
        from scenespec.demo.pipeline import Pipeline  # noqa: PLC0415 - needs torch and the GPU

        start = time.time()
        self.pipeline = Pipeline(f"{CACHE}/mujoco_menagerie")
        self.load_seconds = round(time.time() - start, 1)

    @modal.method()
    def write(self, sentence: str) -> dict:
        """The entry's scene for one sentence with its checks, and base Gemma's scene with its checks."""
        from scenespec.checker import check_output  # noqa: PLC0415
        from scenespec.eval import donor_voted_answers  # noqa: PLC0415
        from scenespec.geometry import Contract  # noqa: PLC0415
        from scenespec.make_items import one_sentence  # noqa: PLC0415
        from scenespec.simcheck import check_sim  # noqa: PLC0415

        start = time.time()
        try:
            task, sizes, status = one_sentence(sentence)
        except SystemExit as refusal:
            return dict(sentence=sentence, read=False, reason=str(refusal))
        settles = lambda spec, relation: check_sim(spec, relation, self.pipeline.menagerie)  # noqa: E731
        answers = self.pipeline.write(task)
        voted, steps = donor_voted_answers([task], {task["id"]: answers}, self.pipeline.names, settles)
        contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
        verdict = lambda text: {
            k: v
            for k, v in check_output(text, contract, sizes, sim=settles).items()
            if k in ("stage1", "stage2", "stage3", "passed", "reason")
        }  # noqa: E731
        scene = voted[task["id"]]["greedy"]
        return dict(
            sentence=sentence,
            read=True,
            task=task,
            size_range_on_file=status,
            name_in_training_list=task["object_name"] in self.pipeline.names,
            vote_step=next(iter(steps)),
            scene=scene,
            checks=verdict(scene),
            base_scene=answers["base"],
            base_checks=verdict(answers["base"]),
            seconds=round(time.time() - start, 1),
            model_load_seconds=self.load_seconds,
        )


def _need_token():
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set: the base model is gated and the adapter's repository is private")


@app.local_entrypoint()
def download():
    _need_token()
    print(fetch.remote())


@app.local_entrypoint()
def write(sentences: str):
    """Write scenes for the sentences (separated by |) and save a task file for each one that passes the checker."""
    _need_token()
    sys.path.insert(0, str(REPO))
    from scenesuite import runs  # noqa: PLC0415 - the entry point is loaded from its file, before the repository is on the path

    began = time.time()
    results = list(Writer().write.map([s.strip() for s in sentences.split("|") if s.strip()]))
    gpu_seconds = round(time.time() - began)
    for r in results:
        if not r["read"]:
            print(f'NOT READ   "{r["sentence"]}": {r["reason"][:200]}')
            continue
        task = dict(
            r["task"],
            contract=dict(
                r["task"]["contract"], object_name=r["task"]["object_name"], target_name=r["task"]["target_name"]
            ),
        )
        key = run_key(task)
        record = dict(
            id=key,
            text=task["text"],
            contract=task["contract"],
            scene=json.loads(r["scene"]) if r["checks"]["stage1"] else r["scene"],
            written=dict(
                by="the entry's adapter with its donor vote, live",
                image=HALO_IMAGE,
                gpu=GPU,
                vote_step=r["vote_step"],
                name_in_training_list=r["name_in_training_list"],
                size_range_on_file=r["size_range_on_file"],
                checks=r["checks"],
                base_scene=r["base_scene"],
                base_checks=r["base_checks"],
                seconds=r["seconds"],
            ),
        )
        if r["checks"]["passed"]:
            runs.write_json(runs.run_dir(key) / "task.json", record)
        print(
            f'{"PASSED" if r["checks"]["passed"] else "FAILED":10} "{r["sentence"]}" -> {key}: tuned {r["checks"]["reason"] or "passes"}; base Gemma '
            f"{'passes' if r['base_checks']['passed'] else 'fails (' + r['base_checks']['reason'] + ')'}; {r['seconds']} s; {r['size_range_on_file'][:60]}"
        )
    read = [r for r in results if r["read"]]
    print(
        dict(
            sentences=len(results),
            read=len(read),
            tuned_passed=sum(r["checks"]["passed"] for r in read),
            base_passed=sum(r["base_checks"]["passed"] for r in read),
            wall_seconds=gpu_seconds,
            estimated_dollars=round(gpu_seconds * DOLLARS_PER_GPU_SECOND, 2),
        )
    )
