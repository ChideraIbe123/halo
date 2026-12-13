"""The live demo as two Modal functions in one app.

  front   a small CPU web function. It checks every request (the sentence with the task parser, a throttle, the
          per-person daily cap and the credit budget) and answers refusals, /status and repeated sentences by itself. No GPU
          starts for them. There is no token: the per-person cap and the budget, enforced here, are what bound the money. Browsers are allowed only from the
          demo Space's own address (CORS).
  Web     the GPU class: the model stays loaded while requests come, and the container stops after IDLE_S idle seconds.
          It has no web address of its own; only `front` calls it. One container at most.

POST /run {"sentence": "..."} answers at once: a stored
answer, or a job id; GET /job/<id> (same header) gives the stage and elapsed seconds, then the answer: base Gemma
("before", the adapter off) and the entry ("after") for the same sentence. GET /status gives the limits.
Settings are read from the environment at deploy time and fixed in the image:

    DEMO_ADAPTER    the adapter: a Hub ID or a folder on the volume          (default: ADAPTER below)
    DEMO_NAMES      the names file the vote uses, a repo path                 (default: NAMES below)
    DEMO_GPU        GPU type                                                  (default: GPU below)
    DEMO_IDLE_S     seconds the GPU container stays up after a request        (default 30)
    DEMO_PERSON_CAP live requests a day per person, UTC (by network address)  (default 2)
    DEMO_BUDGET_USD the GPU credit the demo may spend, counted at USD_PER_RUN a live request (default 12)

    modal deploy scenespec/cloud/demo_web.py                      # deploy (prints the URL of `front`)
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
ADAPTER = os.environ.get("DEMO_ADAPTER", "Chidera123/gemma4-26b-a4b-lora-main")          # the one place the demo's adapter is named; the repo root holds the adapter trained on set v12 plus multi-object rows, seed 0
ADAPTER_LABEL = os.environ.get("DEMO_ADAPTER_LABEL", "v12 plus multi-object rows, seed 0")                     # part of the key of stored answers: change it with the adapter, so no answer of an earlier adapter comes back
NAMES = os.environ.get("DEMO_NAMES", "scenespec/data/train_names_v12.json")              # its names file (the names with a scene row in training set v12): the vote leaves these names alone
GPU = os.environ.get("DEMO_GPU", "A100-80GB")          # 80 GB fits the model (54.4 GB peak); same request times as an H100 at 2.69 against 4.29 dollars an hour
IDLE_S = int(os.environ.get("DEMO_IDLE_S", "30"))
BUDGET_USD = float(os.environ.get("DEMO_BUDGET_USD", "12"))          # the account's remaining Modal credit, less a margin; live runs stop when it is spent
USD_PER_RUN = 0.25          # counted per live request: a cold start (about 260 s to load, 55 s to answer on an A100) costs about this; a warm one about 0.06
PERSON_CAP = int(os.environ.get("DEMO_PERSON_CAP", "2"))          # per person per UTC day; a person is a network address, kept only as a salted hash
ORIGINS = ["https://chidera123-demo.static.hf.space", "https://chidera123-demo.hf.space"]          # the demo Space's page (a static Space is served from the first)
RUNS_PER_MINUTE = 4          # live-request attempts a minute, all callers together
GPU_LIMIT_S = 180          # one live request's GPU call is stopped after this (a warm request takes about 55 s)
STARTUP_LIMIT_S = 300          # a GPU container that has not loaded the model by then is stopped (a first start on a new image took about 260 s)
SETTINGS = {"DEMO_ADAPTER": ADAPTER, "DEMO_ADAPTER_LABEL": ADAPTER_LABEL, "DEMO_NAMES": NAMES, "DEMO_GPU": GPU, "DEMO_IDLE_S": str(IDLE_S), "DEMO_PERSON_CAP": str(PERSON_CAP), "DEMO_BUDGET_USD": str(BUDGET_USD)}
SHAPE_CACHE = f"{MOUNT}/shape_cache"          # shapes for pictures are fetched from the private shape repo on first use and kept here on the volume
MAX_CHARS = 300
NEVER = ("results", "__pycache__", "*.pyc", "sft_*", "train_v*", "*test_v0*", "*fresh_v0*", "*heldout_v1*", "*heldout_v2*", "heldout_rare*", "rl_pool*", "broad_v10*", "name_pool*", "meshes_v0", "gallery_v3u", "compare_v0", "pictures",
         "clips", "*.png.bak", "mesh_sheet*", "scenes_v0_montage.jpg", "trial", "space")
FRONT_ONLY = ("media", "library", "sim", "analysis", "teacher", "tests", "configs", "sizes", "cloud", "demo", "replay_*", "mesh_table*", "*.jsonl", "*.csv", "*evidence*", "*estimates*")          # the front needs the parser and the size ranges only

app = modal.App("web-job")
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([]).apt_install("fonts-dejavu-core", "ffmpeg", "libegl1", "libgl1", "libosmesa6", "libglfw3")
         .run_commands("pip install 'mujoco==3.17.0' 'fastapi[standard]>=0.115'")
         .env({"HF_HOME": f"{MOUNT}/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONPATH": "/checkout", "MUJOCO_GL": os.environ.get("DEMO_GL", "egl"), "SCENESPEC_SHAPE_DIR": SHAPE_CACHE, **SETTINGS}))
front_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]>=0.115").env({"PYTHONPATH": "/checkout", **SETTINGS})
if modal.is_local():
    staged = Path(tempfile.mkdtemp(prefix="web_job_")) / "scenespec"
    shutil.copytree(Path(__file__).resolve().parents[1], staged, ignore=shutil.ignore_patterns(*NEVER))
    image = image.add_local_dir(staged, "/checkout/scenespec")
    small = Path(tempfile.mkdtemp(prefix="web_front_")) / "scenespec"
    shutil.copytree(Path(__file__).resolve().parents[1], small, ignore=shutil.ignore_patterns(*NEVER, *FRONT_ONLY))
    front_image = front_image.add_local_dir(small, "/checkout/scenespec")
volume = modal.Volume.from_name("halo-runs", version=2)
counts = modal.Dict.from_name("web-job-counts", create_if_missing=True)          # {UTC date: live requests started, "total v2": live requests started since demo v2}
stored = modal.Dict.from_name("web-job-stored", create_if_missing=True)
jobs = modal.Dict.from_name("web-job-jobs", create_if_missing=True)          # {job id: the spawned call, its store key, its start time, its stage}
JOB_LIMIT_S = 500          # a live request still running after this is reported as failed; the page offers a stored example
TOTAL_KEY = "total v2"
BUDGET_KEY = "spent estimate usd"
OUT_OF_CREDIT = "The demo's GPU credit has run out, so live runs are off. The stored examples still work."


def _menagerie():
    from scenespec.bootstrap import bootstrap_menagerie      # noqa: PLC0415

    return bootstrap_menagerie(tempfile.mkdtemp(prefix="web_"))["root"]


@app.cls(image=image, gpu=GPU, volumes={MOUNT: volume}, secrets=[modal.Secret.from_name("huggingface-secret")], max_containers=1, scaledown_window=IDLE_S, timeout=GPU_LIMIT_S, startup_timeout=STARTUP_LIMIT_S)
@modal.concurrent(max_inputs=1)
class Web:
    @modal.enter()
    def load(self):
        import time      # noqa: PLC0415
        import warnings      # noqa: PLC0415

        from scenespec.demo.pipeline import Pipeline      # noqa: PLC0415

        warnings.filterwarnings("ignore")
        start = time.time()
        self.pipeline = Pipeline(_menagerie(), adapter=ADAPTER, names=Path("/checkout") / NAMES)
        self.load_seconds = round(time.time() - start, 1)
        import hashlib      # noqa: PLC0415

        from huggingface_hub import snapshot_download      # noqa: PLC0415

        folder = Path(ADAPTER) if Path(ADAPTER).exists() else Path(snapshot_download(ADAPTER, allow_patterns=["adapter_model.safetensors", "adapter_config.json"]))
        self.adapter_sha256 = hashlib.sha256((folder / "adapter_model.safetensors").read_bytes()).hexdigest()[:12]          # which adapter file answered

    @modal.method()
    def run(self, sentence: str, job: str = "") -> dict:
        import torch      # noqa: PLC0415

        def stage(name):
            if job:
                jobs[job] = dict(jobs.get(job, {}), stage=name)

        Path(SHAPE_CACHE).mkdir(parents=True, exist_ok=True)
        before = sum(1 for _ in Path(SHAPE_CACHE).rglob("*.npz"))
        answer = self.pipeline.run(sentence, progress=stage)
        if sum(1 for _ in Path(SHAPE_CACHE).rglob("*.npz")) != before:          # a shape was fetched: keep it on the volume for the next container
            volume.commit()
        return dict(answer, model_load_seconds=self.load_seconds, gpu=GPU, adapter=ADAPTER_LABEL, adapter_sha256=self.adapter_sha256, gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))


@app.function(image=front_image, cpu=0.125, memory=256, max_containers=1, scaledown_window=2, timeout=60)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def front():
    import datetime      # noqa: PLC0415
    import hashlib      # noqa: PLC0415
    import time      # noqa: PLC0415
    import uuid      # noqa: PLC0415

    import secrets      # noqa: PLC0415

    from fastapi import FastAPI, HTTPException, Request      # noqa: PLC0415
    from fastapi.middleware.cors import CORSMiddleware      # noqa: PLC0415
    from pydantic import BaseModel      # noqa: PLC0415

    from scenespec.make_items import one_sentence      # noqa: PLC0415 - standard library only: the task parser and the size ranges

    class Ask(BaseModel):
        sentence: str

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["POST", "GET"], allow_headers=["content-type"])
    today = lambda: datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")      # noqa: E731

    if "person salt" not in counts:
        counts["person salt"] = secrets.token_hex(16)
    salt = counts["person salt"]

    def person(request):
        """A salted hash of the caller's network address (the last hop Modal's proxy saw, which a caller cannot forge); the address itself is never stored."""
        forwarded = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
        address = forwarded[-1] if forwarded else (request.client.host if request.client else "")
        return f"person {today()} " + hashlib.sha256(f"{salt}|{address}".encode()).hexdigest()[:16]

    def limits(request=None):
        spent = counts.get(BUDGET_KEY, 0.0)
        out = dict(budget_usd=BUDGET_USD, spent_estimate_usd=round(spent, 2), runs_left=max(0, int((BUDGET_USD - spent) // USD_PER_RUN)), person_cap=PERSON_CAP)
        if request is not None:
            mine = counts.get(person(request), 0)
            out.update(person_used_today=mine, person_left_today=max(0, PERSON_CAP - mine), person_code=person(request)[-6:])          # a short code of the salted hash, so a caller can tell the count is theirs
        return out

    @api.get("/status")
    def status(request: Request):          # no GPU: what the page needs to know
        return dict(limits(request), gpu=GPU, idle_window_seconds=IDLE_S, adapter=ADAPTER_LABEL)

    @api.post("/run")
    def run(ask: Ask, request: Request):
        recent = [t for t in counts.get("recent runs", []) if time.time() - t < 60]
        if len(recent) >= RUNS_PER_MINUTE:
            raise HTTPException(status_code=429, detail=dict(limit="minute", message="Too many live requests in the last minute; please wait a minute. The stored examples still work."))
        counts["recent runs"] = recent + [time.time()]
        sentence = " ".join(ask.sentence.split())
        if not sentence or len(sentence) > MAX_CHARS:
            raise HTTPException(status_code=422, detail=f"the sentence must have 1 to {MAX_CHARS} characters")
        try:
            one_sentence(sentence)
        except SystemExit as stop:          # the task parser cannot read the sentence: refused here, on CPU
            raise HTTPException(status_code=422, detail=str(stop)) from None
        key = hashlib.sha256(f"v2|{ADAPTER}|{ADAPTER_LABEL}|{NAMES}|{sentence.lower()}".encode()).hexdigest()          # v2: both sides; no single-side answer of v1 comes back
        kept = stored.get(key)
        if kept is not None:
            return dict(kept, live=False)
        day, now = today(), limits(request)
        if now["person_left_today"] <= 0:
            raise HTTPException(status_code=429, detail=dict(limit="person", message=f"You've used your {PERSON_CAP} live tries for today. They reset at 00:00 UTC; the stored examples still work."))
        if now["runs_left"] <= 0:
            raise HTTPException(status_code=429, detail=dict(limit="credit", message=OUT_OF_CREDIT))
        job = uuid.uuid4().hex
        try:
            call = Web().run.spawn(sentence, job)          # answered at once; the page asks /job/<id> until the result is ready
        except Exception:      # noqa: BLE001 - Modal would not start the GPU (no credit left): say so, count nothing
            raise HTTPException(status_code=429, detail=dict(limit="credit", message=OUT_OF_CREDIT)) from None
        counts[day] = counts.get(day, 0) + 1
        counts[BUDGET_KEY] = counts.get(BUDGET_KEY, 0.0) + USD_PER_RUN
        counts[person(request)] = now["person_used_today"] + 1
        jobs[job] = dict(key=key, started=time.time(), stage="starting GPU")
        jobs[job] = dict(jobs[job], call=call.object_id)
        return dict(job=job, done=False, stage="starting GPU", elapsed_s=0, limits=limits(request))

    @api.get("/job/{job}")
    def job_state(job: str, request: Request):
        info = jobs.get(job)
        if info is None or "call" not in info:
            raise HTTPException(status_code=404, detail="no such job")
        elapsed = round(time.time() - info["started"], 1)
        try:
            answer = modal.FunctionCall.from_id(info["call"]).get(timeout=0)
        except modal.exception.FunctionTimeoutError:          # the GPU call hit its limit (a subclass of TimeoutError: caught first)
            return dict(job=job, done=True, failed=f"the GPU time limit of {GPU_LIMIT_S} s was reached", elapsed_s=elapsed)
        except TimeoutError:          # not finished yet
            if elapsed > JOB_LIMIT_S:
                return dict(job=job, done=True, failed=f"no answer after {JOB_LIMIT_S} s", elapsed_s=elapsed)
            return dict(job=job, done=False, stage=info.get("stage", "starting GPU"), elapsed_s=elapsed)
        except Exception as error:      # noqa: BLE001 - the job failed: say so plainly
            if any(w in str(error).lower() for w in ("credit", "billing", "payment", "spend")):
                return dict(job=job, done=True, failed=OUT_OF_CREDIT, credit=True, elapsed_s=elapsed)
            return dict(job=job, done=True, failed=f"the job failed ({type(error).__name__})", elapsed_s=elapsed)
        if not (isinstance(answer, dict) and any(isinstance(answer.get(s), dict) and answer[s].get("badges") and not answer[s].get("no_answer") for s in ("before", "after"))):
            return dict(job=job, done=True, failed="the model gave no answer this time", elapsed_s=elapsed, limits=limits(request))          # never stored: asking again runs again
        stored[info["key"]] = answer
        return dict(answer, job=job, done=True, live=True, elapsed_s=elapsed, limits=limits(request))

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
