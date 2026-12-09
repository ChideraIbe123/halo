"""The live demo's pipeline: one task sentence in; for base Gemma (adapter off) and for the entry (the adapter with the
donor vote), the scene spec, the four checks of video v11, a picture, a clip and the MuJoCo file out. The model is
loaded once and kept; prompts, the donor vote (three fast donors) and the checks are the eval command's own
functions. Demo only: no score comes from here.
"""
import base64
import io
import json
import subprocess
import tempfile
import time
from pathlib import Path

from scenespec.eval import DONOR_DIRECT_TOKENS, MODEL, REVISION, donor_voted_answers
from scenespec.make_items import one_sentence
from scenespec.prompt import build_fewshot_messages, build_prompt, build_size_question

DATA = Path(__file__).parents[1] / "data"
ADAPTER = "Chidera123/gemma4-26b-a4b-lora-main"          # defaults; the endpoint passes its own (scenespec/cloud/demo_web.py)
NAMES = DATA / "train_names_v12.json"
STRENGTH, NEW_TOKENS, CLIP_FPS, CLIP_SECONDS = 0.5, 256, 15, 8
BADGES = ("valid output", "sizes and fit", "scene settles", "arm places it")          # video v11's four checks; the second covers every stage 2 check
NO_ANSWER = "the model gave no answer this time"
PLAIN = {"object_fits_target": "object doesn't fit the target", "target_size_plausible": "target wrong size", "not_in_goal_at_start": "object already in the goal",
         "object_size_plausible": "object wrong size", "kind_matches_relation": "wrong kind of target", "graspable_width": "too wide for the gripper",
         "compiles": "scene doesn't build", "model_is_trusted": "scene not trusted", "no_penetration_at_start": "things overlap at the start",
         "object_clear_of_target_at_start": "object touches the target at the start", "robot_clear_of_scene_at_start": "arm touches the scene at the start",
         "object_stays_put": "object slides or falls", "object_at_rest": "object doesn't come to rest", "object_on_table": "object falls off the table",
         "no_penetration_at_rest": "things overlap at rest", "not_in_goal_at_rest": "object ends up in the goal by itself",
         "arm:path_reachable": "arm can't reach", "arm:object_lifted": "arm doesn't lift it", "arm:object_carried": "arm drops it",
         "arm:goal_reached": "arm doesn't get it into the goal", "arm:object_released": "arm doesn't let go", "arm:object_at_rest": "object doesn't settle after placing"}          # the failure bar's wording, extended to every check


def plain(check):
    return PLAIN.get(check, "not a valid output" if check.startswith("stage1:") else check)


def badges_of(valid, checks, sim, arm):
    """{badges, reasons, failed}: badge k is red exactly when reasons[k] is not empty. valid: False for an answer that is
    not a valid spec; checks: stage 2 {check: True/False/None}; sim: stage 3 {check: bool}; arm: {check: bool}, or None
    where the arm did not run. failed is the reasons in badge order, each once."""
    if not valid:
        reasons = [["not a valid output"], [], [], []]
        return dict(badges=[False, None, None, None], reasons=reasons, failed=reasons[0])
    reasons = [[], [plain(k) for k, v in (checks or {}).items() if v is False], [plain(k) for k, v in (sim or {}).items() if not v], [plain(f"arm:{k}") for k, v in (arm or {}).items() if not v]]
    badges = [True, (not reasons[1]) if checks else None, (not reasons[2]) if sim else None, (not reasons[3]) if arm else None]
    failed = list(dict.fromkeys(text for group in reasons for text in group))
    return dict(badges=badges, reasons=reasons, failed=failed)


ARM_TEXT = {text: key.removeprefix("arm:") for key, text in PLAIN.items() if key.startswith("arm:")}


def rejudge(saved):
    """A side judged before badges_of existed, with its badges, reasons and failed recomputed from its saved checks and
    sim; the arm's checks come from its saved arm badge and failure text when the side has no `arm`."""
    if saved.get("no_answer") or not saved.get("badges") or saved["badges"][0] is not True:
        return dict(saved, **({} if saved.get("no_answer") else badges_of(False, None, None, None)))
    arm = saved.get("arm")
    if arm is None and saved["badges"][3] is not None:
        arm = {ARM_TEXT[t]: False for t in saved.get("failed", []) if t in ARM_TEXT} or {"all": True}
    return dict(saved, arm=arm, **badges_of(True, saved.get("checks"), saved.get("sim"), arm))


def side(task, text, sizes, menagerie, verdict=None):
    """One answer judged as video v11 shows it: badges_of's {badges: [valid output, sizes and fit, scene settles, arm
    places it], reasons, failed} plus passes: checker stages 1 to 3, as the eval command counts them. `verdict`, when
    given, is a saved result row of the eval command and supplies stages 1 to 3 (stored examples); the arm always runs
    here. An empty answer says so (NO_ANSWER) instead of a parse error."""
    if not (text or "").strip():
        return dict(badges_of(False, None, None, None), failed=[NO_ANSWER], reasons=[[NO_ANSWER], [], [], []], passes=False, mjcf=None, no_answer=True)
    from scenespec.compile import build_scene_spec      # noqa: PLC0415 - needs mujoco
    from scenespec.controller import check_controller      # noqa: PLC0415
    from scenespec.geometry import STAGE4_UNSUPPORTED_OBJECTS, Contract, check_geometry      # noqa: PLC0415
    from scenespec.simcheck import check_sim      # noqa: PLC0415
    from scenespec.spec import SpecError, parse_spec      # noqa: PLC0415

    try:
        spec = parse_spec(text or "")
    except SpecError as error:
        return dict(badges_of(False, None, None, None), passes=False, mjcf=None, stage1_reason=error.reason)
    contract = Contract(object_name=task["object_name"], target_name=task["target_name"], **task["contract"])
    geometry = dict(verdict["checks"]) if verdict else check_geometry(spec, contract, sizes)
    sim, _ = check_sim(spec, contract.relation, Path(menagerie))
    settles = all(sim.values())
    arm = None
    if settles and contract.object_name not in STAGE4_UNSUPPORTED_OBJECTS:
        arm, _ = check_controller(spec, contract.relation, Path(menagerie))
    passes = verdict["passed"] if verdict else (all(v is not False for v in geometry.values()) and settles)
    mjcf = None
    if settles:
        scene = build_scene_spec(spec, Path(menagerie))
        scene.compile()
        mjcf = scene.to_xml()
    return dict(badges_of(True, geometry, sim, arm), passes=passes, mjcf=mjcf, checks=geometry, sim=sim, arm=arm)


def object_box(text):
    try:
        size = json.loads(text)["object"]["size_m"]
    except (TypeError, ValueError, KeyError):
        return None
    return size if isinstance(size, list) and len(size) == 3 and all(isinstance(v, (int, float)) for v in size) else None


def pinned_row(task, entry_text, base_text):
    """Video v11: one library variant for the object on both sides, chosen from the entry's box, only of the same kind and
    only in its resting pose on every side that builds a scene; None draws the plain box on both sides."""
    from scenespec.library import shapes      # noqa: PLC0415

    entry_box, base_box = object_box(entry_text), object_box(base_text)
    if entry_box is None:
        return None
    return shapes.resting_row(task["contract"]["object"], entry_box, [base_box] if base_box is not None else [])


def both_sides(task, base_text, entry_text, sizes, menagerie, verdicts=(None, None), clip=True):
    """{"before": ..., "after": ...}: each side judged and drawn with the same variant (video v11's rule)."""
    row = pinned_row(task, entry_text, base_text)
    out = {}
    for name, text, verdict in (("before", base_text, verdicts[0]), ("after", entry_text, verdicts[1])):
        judged = side(task, text, sizes, menagerie, verdict)
        judged["spec"] = text
        if judged.get("sim", {}).get("compiles"):          # a scene that builds is drawn; the arm's clip only where it settles
            judged.update(render(text, task, menagerie, clip=clip and judged["badges"][2], pinned=True, row=row))
        out[name] = judged
    return out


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
        """The answers the eval command would make for one task: base Gemma with the plain prompt (the adapter off),
        the adapter at full strength, and for a name outside the training list the three fast donors."""
        prompt = [{"role": "user", "content": build_prompt(task["text"], task["contract"])}]
        entry = dict(greedy=self._answer(prompt, NEW_TOKENS))
        with self.model.disable_adapter():
            entry["base"] = self._answer(prompt, NEW_TOKENS)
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
        """Both answers for one sentence. `progress(stage)`, when given, is told each stage as it begins."""
        say = progress or (lambda stage: None)      # noqa: E731
        from scenespec.simcheck import check_sim      # noqa: PLC0415 - needs mujoco

        clock, seconds = time.time(), {}

        def lap(name):
            nonlocal clock
            seconds[name], clock = round(time.time() - clock, 2), time.time()

        task, sizes, status = one_sentence(sentence)          # raises SystemExit with the parser's reason for a sentence it cannot read
        say("writing both scenes")
        entry = self.write(task)
        lap("model")
        say("running checks")
        voted, steps = donor_voted_answers([task], {task["id"]: entry}, self.names, lambda spec, relation: check_sim(spec, relation, self.menagerie))
        sides = both_sides(task, entry["base"], voted[task["id"]]["greedy"], sizes, self.menagerie)
        lap("checks_and_pictures")
        return dict(sentence=sentence, object=task["contract"]["object"], target=task["contract"]["target"], relation=task["contract"]["relation"], object_name=task["object_name"],
                    name_in_training_list=task["object_name"] in self.names, size_range_on_file=status, vote_step=next(iter(steps)), answers=entry, seconds=seconds, **sides)


def find_font():
    for folder in ("/usr/share/fonts", "/usr/local/lib", "/usr/lib"):
        found = sorted(Path(folder).rglob("DejaVuSans.ttf")) if Path(folder).exists() else []
        if found:
            return str(found[0])
    raise RuntimeError("no DejaVuSans.ttf in the container: install fonts-dejavu-core")


def render(spec_text, task, menagerie, clip=True, pinned=False, row=None):
    """{"picture": JPEG as base64, "clip": H.264 MP4 as base64 or None, "mesh": bool, "shape_source", "shape"}: cosmetic.
    Without `pinned`: the shape library first (scenespec/library/shapes.py), then the mesh table, then the box. With
    `pinned` (video v11): `row` in its resting pose, else the plain box. Looks only: the physics uses the box."""
    from PIL import Image      # noqa: PLC0415

    from scenespec.analysis import look      # noqa: PLC0415 - needs mujoco and a GL backend
    from scenespec.spec import parse_spec      # noqa: PLC0415

    if not Path(look.FONT).exists():
        look.FONT = find_font()
    scene = look.Scene(parse_spec(spec_text), task, Path(menagerie), mesh="pinned" if pinned else "library", row=row)
    buffer = io.BytesIO()
    Image.fromarray(scene.still()).save(buffer, "JPEG", quality=88)
    used = getattr(scene, "library_row", None)
    out = dict(picture=base64.b64encode(buffer.getvalue()).decode(), clip=None, mesh=scene.has_mesh, shape_source=scene.shape_source, shape=f'{used["category"]}: {used["title"]}' if used else None)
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
