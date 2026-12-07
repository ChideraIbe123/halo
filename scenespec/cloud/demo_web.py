"""The private live demo as a Modal web endpoint: POST {"sentence": "..."} with the header `x-demo-token`.
One GPU container at most, scaled to zero when idle. The token is the Modal secret `web-token` (DEMO_TOKEN), also
kept in the git-ignored .env; it is never in the repo. Costs money while a container is up: see MODAL_LOG.md.

    modal deploy scenespec/cloud/demo_web.py                      # deploy (prints the URL)
    modal run scenespec/cloud/demo_web.py::render_test            # CPU-only check of the picture and clip path
    modal app stop web-job                                        # take it down
"""
import os
import shutil
import tempfile
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MOUNT = "/mnt/halo"
GPU, IDLE_S = "H100", 120
NEVER = ("results", "__pycache__", "*.pyc", "sft_*", "train_v*", "*test_v0*", "*fresh_v0*", "*heldout_v1*", "*heldout_v2*", "heldout_rare*", "rl_pool*", "broad_v10*", "name_pool*", "meshes_v0", "gallery_v3u", "compare_v0", "pictures",
         "clips", "*.png.bak", "mesh_sheet*", "scenes_v0_montage.jpg", "trial", "space")

app = modal.App("web-job")
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([]).apt_install("fonts-dejavu-core", "ffmpeg", "libegl1", "libgl1", "libosmesa6", "libglfw3")
         .run_commands("pip install 'mujoco==3.17.0' 'fastapi[standard]>=0.115'")
         .env({"HF_HOME": f"{MOUNT}/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/checkout", "MUJOCO_GL": os.environ.get("DEMO_GL", "egl")}))
if modal.is_local():
    staged = Path(tempfile.mkdtemp(prefix="web_job_")) / "scenespec"
    shutil.copytree(Path(__file__).resolve().parents[1], staged, ignore=shutil.ignore_patterns(*NEVER))
    image = image.add_local_dir(staged, "/checkout/scenespec")
volume = modal.Volume.from_name("halo-runs", version=2)


def _menagerie():
    from scenespec.bootstrap import bootstrap_menagerie      # noqa: PLC0415

    return bootstrap_menagerie(tempfile.mkdtemp(prefix="web_"))["root"]


@app.cls(image=image, gpu=GPU, volumes={MOUNT: volume}, secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("web-token")], max_containers=1, scaledown_window=IDLE_S, timeout=600)
@modal.concurrent(max_inputs=1)
class Web:
    @modal.enter()
    def load(self):
        import time      # noqa: PLC0415
        import warnings      # noqa: PLC0415

        from scenespec.demo.pipeline import Pipeline      # noqa: PLC0415

        warnings.filterwarnings("ignore")
        start = time.time()
        self.pipeline = Pipeline(_menagerie())
        self.load_seconds = round(time.time() - start, 1)

    @modal.asgi_app()
    def web(self):
        import hmac      # noqa: PLC0415

        from fastapi import FastAPI, Header, HTTPException      # noqa: PLC0415
        from fastapi.middleware.cors import CORSMiddleware      # noqa: PLC0415
        from pydantic import BaseModel      # noqa: PLC0415

        class Ask(BaseModel):
            sentence: str

        api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["POST", "GET"], allow_headers=["*"])

        def allowed(token):
            if not token or not hmac.compare_digest(token, os.environ["DEMO_TOKEN"]):
                raise HTTPException(status_code=401, detail="missing or wrong x-demo-token")

        @api.get("/ready")
        def ready(x_demo_token: str = Header(default="")):
            allowed(x_demo_token)
            return dict(ready=True, model_load_seconds=self.load_seconds, gpu=GPU)

        @api.post("/run")
        def run(ask: Ask, x_demo_token: str = Header(default="")):
            allowed(x_demo_token)
            try:
                return self.pipeline.run(ask.sentence.strip()[:300])
            except SystemExit as stop:          # the task parser cannot read the sentence
                raise HTTPException(status_code=422, detail=str(stop)) from None

        return api


def _render_once(gl):
    import json      # noqa: PLC0415
    import time      # noqa: PLC0415
    import warnings      # noqa: PLC0415

    if gl:
        os.environ["MUJOCO_GL"] = gl          # before mujoco is imported
    from scenespec.demo.pipeline import render      # noqa: PLC0415

    warnings.filterwarnings("ignore")
    task = json.loads(Path("/checkout/scenespec/data/dev_v0.jsonl").read_text().splitlines()[0])
    text = '{"version": 0, "object": {"shape": "box", "size_m": [0.12, 0.07, 0.06], "xy_m": [0.42, -0.16], "yaw_rad": 0.0}, "target": {"kind": "container", "footprint": "round", "half_m": 0.1, "height_m": 0.12, "xy_m": [0.58, 0.14]}}'
    start = time.time()
    out = render(text, task, _menagerie())
    return dict(task=task["text"], gl=os.environ.get("MUJOCO_GL"), seconds=round(time.time() - start, 1), picture_bytes=len(out["picture"]) * 3 // 4, clip_bytes=len(out["clip"] or "") * 3 // 4, mesh=out["mesh"], picture=out["picture"])


@app.function(image=image, cpu=4, timeout=600)
def render_test(gl: str = "osmesa") -> dict:
    """No GPU: one dev scene through the picture and clip path with software rendering."""
    return _render_once(gl)


@app.function(image=image, gpu="T4", timeout=600)
def render_test_gpu(gl: str = "egl") -> dict:
    """A small GPU: the same with EGL, the backend the endpoint uses."""
    return _render_once(gl)


@app.local_entrypoint()
def main(gpu: bool = False, out: str = ""):
    import base64      # noqa: PLC0415

    result = (render_test_gpu if gpu else render_test).remote()
    if out:
        Path(out).write_bytes(base64.b64decode(result["picture"]))
    print({k: v for k, v in result.items() if k != "picture"})
