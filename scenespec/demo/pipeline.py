"""The live demo's pipeline: one task sentence in; the scene spec, every check, a picture, a clip and the MuJoCo
file out. The model is loaded once and kept; prompts, the donor vote (three fast donors) and the checks are the
eval command's own functions. Private demo only: no score comes from here.
"""
import base64
import io
import json
import subprocess
import tempfile
import time
from pathlib import Path

from scenespec.eval import DONOR_BATCH, DONOR_DIRECT_TOKENS, MODEL, REVISION, donor_voted_answers
from scenespec.make_items import one_sentence
from scenespec.prompt import build_fewshot_messages, build_prompt, build_size_question

DATA = Path(__file__).parents[1] / "data"
ADAPTER = "Chidera123/gemma4-26b-a4b-lora-main"          # defaults; the endpoint passes its own (scenespec/cloud/demo_web.py)
NAMES = DATA / "train_names_v12.json"
STRENGTH, NEW_TOKENS, CLIP_FPS, CLIP_SECONDS = 0.5, 256, 15, 8


class Pipeline:
    def __init__(self, menagerie, adapter=ADAPTER, names=NAMES):
        import torch      # noqa: PLC0415 - only the GPU container has it
        from huggingface_hub import snapshot_download      # noqa: PLC0415
        from peft import PeftModel      # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoTokenizer      # noqa: PLC0415

        self.torch, self.menagerie = torch, Path(menagerie)
        path = snapshot_download(MODEL, revision=REVISION)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
        self.model = PeftModel.from_pretrained(model, adapter if Path(adapter).exists() else snapshot_download(adapter)).eval()
        self.layers = [(m, dict(m.scaling)) for m in self.model.modules() if isinstance(getattr(m, "scaling", None), dict) and m.scaling]
        self.names = set(json.loads(Path(names).read_text())["names"])
        self.examples = [json.loads(line) for line in (DATA / "fewshot_v0.jsonl").read_text().splitlines() if line.strip()]

    def _answer(self, chat, new_tokens):
        encoded = self.tokenizer.apply_chat_template([chat], add_generation_prompt=True, enable_thinking=False, padding=True, return_tensors="pt", return_dict=True).to(self.model.device)
        with self.torch.inference_mode():
            rows = self.model.generate(**encoded, max_new_tokens=new_tokens, do_sample=False)
        return self.tokenizer.decode(rows[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def write(self, task):
        """The answers the eval command would make for one task: full strength, and for a name outside the training
        list the three fast donors."""
        prompt = [{"role": "user", "content": build_prompt(task["text"], task["contract"])}]
        entry = dict(greedy=self._answer(prompt, NEW_TOKENS))
        if task["object_name"] not in self.names:
            for module, original in self.layers:
                for name, value in original.items():
                    module.scaling[name] = value * STRENGTH
            entry["donor"] = self._answer(prompt, NEW_TOKENS)
            for module, original in self.layers:
                module.scaling.update(original)
            with self.model.disable_adapter():
                entry["fewshot"] = self._answer(build_fewshot_messages(task["text"], task["contract"], self.examples), NEW_TOKENS)
                entry["size_direct"] = self._answer([{"role": "user", "content": build_size_question(task["contract"]["object"])}], DONOR_DIRECT_TOKENS)
        return entry

    def run(self, sentence, progress=None):
        """The answer for one sentence. `progress(stage)`, when given, is told each stage as it begins."""
        say = progress or (lambda stage: None)      # noqa: E731
        from scenespec.cloud.check_scenes import check_one      # noqa: PLC0415 - needs mujoco
        from scenespec.simcheck import check_sim      # noqa: PLC0415

        clock, seconds = time.time(), {}

        def lap(name):
            nonlocal clock
            seconds[name], clock = round(time.time() - clock, 2), time.time()

        task, _, status = one_sentence(sentence)          # raises SystemExit with the parser's reason for a sentence it cannot read
        say("writing scene")
        entry = self.write(task)
        lap("model")
        say("running checks")
        voted, steps = donor_voted_answers([task], {task["id"]: entry}, self.names, lambda spec, relation: check_sim(spec, relation, self.menagerie))
        spec_text = voted[task["id"]]["greedy"]
        row = check_one(task, spec_text, self.menagerie)
        lap("vote_and_checks")
        out = dict(sentence=sentence, object=task["contract"]["object"], target=task["contract"]["target"], relation=task["contract"]["relation"], object_name=task["object_name"],
                   name_in_training_list=task["object_name"] in self.names, size_range_on_file=status, vote_step=next(iter(steps)), spec=spec_text, answers=entry,
                   checks={k: row[k] for k in ("stage1", "reference_free_geometry", "stage3", "verified", "stage4")}, failed=row["failed"] + row.get("stage4_failed", []), mjcf=row.get("mjcf"))
        if row["stage1"] and row["stage3"]:
            say("drawing picture")
            out.update(render(spec_text, task, self.menagerie, clip=row["stage4"] is True))
        lap("picture_and_clip")
        return dict(out, seconds=seconds)


def find_font():
    for folder in ("/usr/share/fonts", "/usr/local/lib", "/usr/lib"):
        found = sorted(Path(folder).rglob("DejaVuSans.ttf")) if Path(folder).exists() else []
        if found:
            return str(found[0])
    raise RuntimeError("no DejaVuSans.ttf in the container: install fonts-dejavu-core")


def render(spec_text, task, menagerie, clip=True):
    """{"picture": JPEG as base64, "clip": H.264 MP4 as base64 or None, "mesh": bool, "shape_source", "shape"}: cosmetic,
    with a real shape where one exists: the shape library first (scenespec/library/shapes.py), then the mesh table,
    then the box (looks only: the physics uses the box)."""
    from PIL import Image      # noqa: PLC0415

    from scenespec.analysis import look      # noqa: PLC0415 - needs mujoco and a GL backend
    from scenespec.spec import parse_spec      # noqa: PLC0415

    if not Path(look.FONT).exists():
        look.FONT = find_font()
    scene = look.Scene(parse_spec(spec_text), task, Path(menagerie), mesh="library")
    buffer = io.BytesIO()
    Image.fromarray(scene.still()).save(buffer, "JPEG", quality=88)
    row = getattr(scene, "library_row", None)
    out = dict(picture=base64.b64encode(buffer.getvalue()).decode(), clip=None, mesh=scene.has_mesh, shape_source=scene.shape_source, shape=f'{row["category"]}: {row["title"]}' if row else None)
    if clip:
        _, frames = scene.attempt()
        frames = frames[:: max(1, round(len(frames) / (CLIP_FPS * CLIP_SECONDS)))]
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "clip.mp4"
            encoder = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{look.WIDTH}x{look.HEIGHT}", "-r", str(CLIP_FPS), "-i", "-",
                                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "26", "-movflags", "+faststart", str(file)], stdin=subprocess.PIPE)
            for frame in frames:
                encoder.stdin.write(frame.tobytes())
            encoder.stdin.close()
            if encoder.wait() == 0:
                out["clip"] = base64.b64encode(file.read_bytes()).decode()
    scene.close()
    return out
