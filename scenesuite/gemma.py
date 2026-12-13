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
LIVE = "live_scenes.jsonl"  # every answer the model gave in a live run, under runs/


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
        from scenespec.geometry import Contract, check_geometry  # noqa: PLC0415
        from scenespec.make_items import one_sentence  # noqa: PLC0415
        from scenespec.simcheck import check_sim  # noqa: PLC0415
        from scenespec.spec import parse_spec  # noqa: PLC0415

        start = time.time()
        try:
            task, sizes, status = one_sentence(sentence)
        except SystemExit as refusal:
            return dict(sentence=sentence, read=False, reason=str(refusal))
        settles = lambda spec, relation: check_sim(spec, relation, self.pipeline.menagerie)  # noqa: E731
        answers = self.pipeline.write(task)
        voted, steps = donor_voted_answers([task], {task["id"]: answers}, self.pipeline.names, settles)
        contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])

        def verdict(text):
            """The checker's verdict, and whether a suite can start from the scene: it passes, or its only gap is
            that no size range is on file to grade the object against (the rule of the team's scene library)."""
            report = check_output(text, contract, sizes, sim=settles)
            usable = report["passed"]
            if report["stage1"] and not usable:
                spec = parse_spec(text)
                geometry = check_geometry(spec, contract, sizes)
                ungraded = geometry.get("object_size_plausible") is None
                usable = (
                    ungraded
                    and all(v is True for k, v in geometry.items() if k != "object_size_plausible")
                    and all(settles(spec, task["contract"]["relation"])[0].values())
                )
            return dict(
                {k: report[k] for k in ("stage1", "stage2", "stage3", "passed", "reason")}, usable=bool(usable)
            )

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

    @modal.method()
    def write_many(self, sentences: list[str], batch: int = 12) -> dict:
        """The entry's scene for every sentence, written in batches, with base Gemma's beside it and the seconds
        each part took. The answers are the ones `Pipeline.write` makes one at a time."""
        from scenespec.checker import check_output  # noqa: PLC0415
        from scenespec.demo.pipeline import NEW_TOKENS, STRENGTH  # noqa: PLC0415
        from scenespec.eval import DONOR_DIRECT_TOKENS, donor_voted_answers  # noqa: PLC0415
        from scenespec.geometry import Contract, check_geometry  # noqa: PLC0415
        from scenespec.make_items import one_sentence  # noqa: PLC0415
        from scenespec.prompt import build_fewshot_messages, build_prompt, build_size_question  # noqa: PLC0415
        from scenespec.simcheck import check_sim  # noqa: PLC0415
        from scenespec.spec import parse_spec  # noqa: PLC0415

        pipe, torch, seconds = self.pipeline, self.pipeline.torch, {}

        def answers(chats, new_tokens, batch=batch):
            out = []
            for k in range(0, len(chats), batch):
                encoded = pipe.tokenizer.apply_chat_template(
                    chats[k : k + batch],
                    add_generation_prompt=True,
                    enable_thinking=False,
                    padding=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to(pipe.model.device)
                with torch.inference_mode():
                    rows = pipe.model.generate(**encoded, max_new_tokens=new_tokens, do_sample=False)
                out += [
                    pipe.tokenizer.decode(row[encoded["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                    for row in rows
                ]
                del encoded, rows
                torch.cuda.empty_cache()
            return out

        def timed(name, work):
            start = time.time()
            result = work()
            seconds[name] = round(time.time() - start, 1)
            return result

        read, refused = [], []
        for n, sentence in enumerate(sentences):
            try:
                task, sizes, status = one_sentence(sentence)
                read.append((dict(task, id=f"breadth_{n:04d}"), sizes, status, sentence))
            except SystemExit as refusal:
                refused.append(dict(sentence=sentence, read=False, reason=str(refusal)[:160]))
        tasks = [r[0] for r in read]
        plain = [[{"role": "user", "content": build_prompt(t["text"], t["contract"])}] for t in tasks]
        entry = {
            t["id"]: dict(greedy=g)
            for t, g in zip(tasks, timed("tuned_scenes", lambda: answers(plain, NEW_TOKENS)), strict=True)
        }
        with pipe.model.disable_adapter():
            for t, b in zip(tasks, timed("base_scenes", lambda: answers(plain, NEW_TOKENS)), strict=True):
                entry[t["id"]]["base"] = b
        unseen = [t for t in tasks if t["object_name"] not in pipe.names]
        if unseen:
            chats = [[{"role": "user", "content": build_prompt(t["text"], t["contract"])}] for t in unseen]
            for module, original in pipe.layers:
                for name, value in original.items():
                    module.scaling[name] = value * STRENGTH
            donors = timed("donor_reduced_strength", lambda: answers(chats, NEW_TOKENS))
            for module, original in pipe.layers:
                module.scaling.update(original)
            with pipe.model.disable_adapter():
                fewshot = timed(
                    "donor_fewshot",
                    lambda: answers(
                        [build_fewshot_messages(t["text"], t["contract"], pipe.examples) for t in unseen],
                        NEW_TOKENS,
                        4,
                    ),
                )
                direct = timed(
                    "donor_size_question",
                    lambda: answers(
                        [[{"role": "user", "content": build_size_question(t["contract"]["object"])}] for t in unseen],
                        DONOR_DIRECT_TOKENS,
                    ),
                )
            for t, a, b, c in zip(unseen, donors, fewshot, direct, strict=True):
                entry[t["id"]].update(donor=a, fewshot=b, size_direct=c)
        settles = lambda spec, relation: check_sim(spec, relation, pipe.menagerie)  # noqa: E731
        voted, _ = timed("vote_and_checks", lambda: donor_voted_answers(tasks, entry, pipe.names, settles))

        def verdict(text, contract, sizes, relation):
            report = check_output(text, contract, sizes, sim=settles)
            usable = report["passed"]
            if report["stage1"] and not usable:
                spec = parse_spec(text)
                geometry = check_geometry(spec, contract, sizes)
                usable = (
                    geometry.get("object_size_plausible") is None
                    and all(v is True for k, v in geometry.items() if k != "object_size_plausible")
                    and all(settles(spec, relation)[0].values())
                )
            return dict(passed=report["passed"], usable=bool(usable), reason=report["reason"])

        start, results = time.time(), []
        for task, sizes, status, sentence in read:
            contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
            scene, base = voted[task["id"]]["greedy"], entry[task["id"]]["base"]
            results.append(
                dict(
                    sentence=sentence,
                    read=True,
                    task=task,
                    size_range_on_file=status,
                    name_in_training_list=task["object_name"] in pipe.names,
                    scene=scene,
                    checks=verdict(scene, contract, sizes, task["contract"]["relation"]),
                    base_scene=base,
                    base_checks=verdict(base, contract, sizes, task["contract"]["relation"]),
                )
            )
        seconds["final_checks"] = round(time.time() - start, 1)
        return dict(
            results=results + refused,
            seconds=seconds,
            model_load_seconds=self.load_seconds,
            unseen_names=len(unseen),
            batch=batch,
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
    with open(runs.RUNS / LIVE, "a", encoding="utf-8") as kept:  # every answer of a paid run is kept, usable or not
        kept.writelines(json.dumps(dict(r, image=HALO_IMAGE, gpu=GPU)) + "\n" for r in results)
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
        if r["checks"]["usable"]:
            record = dict(
                id=key,
                text=task["text"],
                contract=task["contract"],
                scene=json.loads(r["scene"]),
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
            runs.write_json(runs.run_dir(key) / "task.json", record)
        said = lambda c: "passes" if c["passed"] else ("usable, " if c["usable"] else "fails, ") + c["reason"]  # noqa: E731
        print(
            f'{"USABLE" if r["checks"]["usable"] else "NOT USABLE":10} "{r["sentence"]}" -> {key}: tuned {said(r["checks"])}; base Gemma {said(r["base_checks"])}; {r["seconds"]} s; {r["size_range_on_file"][:50]}'
        )
    read = [r for r in results if r["read"]]
    print(
        dict(
            sentences=len(results),
            read=len(read),
            tuned_passed=sum(r["checks"]["passed"] for r in read),
            tuned_usable=sum(r["checks"]["usable"] for r in read),
            base_passed=sum(r["base_checks"]["passed"] for r in read),
            base_usable=sum(r["base_checks"]["usable"] for r in read),
            wall_seconds=gpu_seconds,
            estimated_dollars=round(gpu_seconds * DOLLARS_PER_GPU_SECOND, 2),
        )
    )


@app.local_entrypoint()
def breadth(key: str):
    """Write a scene for every task sentence of runs/<key>/tasks.json in batches, and save the answers and the
    scenes lines a policy run reads: scenes.jsonl from the tuned model, scenes_base.jsonl from base Gemma."""
    _need_token()
    sys.path.insert(0, str(REPO))
    from scenesuite import runs  # noqa: PLC0415 - the entry point is loaded from its file, before the repository is on the path

    folder = runs.run_dir(key)
    sentences = [t["sentence"] for t in runs.read_json(folder / "tasks.json")["tasks"]]
    began = time.time()
    got = Writer().write_many.remote(sentences)
    wall = round(time.time() - began)
    generation = sum(v for k, v in got["seconds"].items() if k not in ("base_scenes", "final_checks"))
    meta = dict(
        key=key,
        sentences=len(sentences),
        read=sum(r["read"] for r in got["results"]),
        seconds=got["seconds"],
        model_load_seconds=got["model_load_seconds"],
        unseen_names=got["unseen_names"],
        wall_seconds=wall,
        tuned_seconds_without_base=round(generation, 1),
        image=HALO_IMAGE,
        gpu=GPU,
        estimated_dollars_whole_run=round(wall * DOLLARS_PER_GPU_SECOND, 2),
        estimated_dollars_tuned_only=round((generation + got["model_load_seconds"]) * DOLLARS_PER_GPU_SECOND, 2),
    )
    for name in ("checks", "base_checks"):
        meta[name] = dict(
            passed=sum(r["read"] and r[name]["passed"] for r in got["results"]),
            usable=sum(r["read"] and r[name]["usable"] for r in got["results"]),
        )
    runs.write_json(folder / "scenes_live.json.gz", dict(meta=meta, results=got["results"]), indent=None)
    line = lambda r, which: dict(
        id=f"{key}-{r['task']['id']}", spec=r[which], relation=r["task"]["contract"]["relation"], sim={}
    )  # noqa: E731
    runs.write_jsonl(
        folder / "scenes.jsonl", [line(r, "scene") for r in got["results"] if r["read"] and r["checks"]["usable"]]
    )
    runs.write_jsonl(
        folder / "scenes_base.jsonl",
        [line(r, "base_scene") for r in got["results"] if r["read"] and r["base_checks"]["usable"]],
    )
    print(meta)
