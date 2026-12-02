"""Compare how the Halo code inside the image and the Halo code of this checkout turn training rows into token ids
and labels, and report which version of the changed files the image holds. CPU only, no model weights.

    modal run scenespec/cloud/render_check.py --data scenespec/data/sft_v3.jsonl --out scenespec/results/render_check_v3.json
"""
import json
import subprocess
from pathlib import Path

import modal

APP_NAME = "scenespec-render-check"
MOUNT = "/mnt/halo"
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
FILES = ("scripts/training/sft.py", "halo/models/peft_targets.py", "halo/model_loading/parallel/peft_setup.py", "halo/data/chat_render.py", "halo/data/completion_spans.py",
         "halo/entrypoints/data_setup.py")
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/newcode")
RENDER = r'''
import hashlib, json, sys
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from halo.data import completion_spans as cs
rows, files = json.loads(sys.argv[1]), json.loads(sys.argv[2])
tokenizer = AutoTokenizer.from_pretrained(snapshot_download(sys.argv[3], revision=sys.argv[4]))
tokenizer.pad_token = "<pad>"
marker = "<|turn>model\n"
eos = cs.resolve_eos_token_ids(tokenizer)
bounds = cs.resolve_span_bounds(tokenizer, marker, eos)
out = dict(halo_file=cs.__file__, span_bounds={k: (list(v) if isinstance(v, tuple) else v) for k, v in bounds._asdict().items()}, rows=[],
           sha256={f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files})
for row in rows:
    text = tokenizer.apply_chat_template(row["prompt"], tokenize=False)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    labels = cs.build_training_labels(ids, tokenizer, marker, True, attention_mask=torch.ones_like(ids), eos_token_ids=eos, span_bounds=bounds)
    out["rows"].append(dict(text=text, input_ids=ids[0].tolist(), labels=labels[0].tolist()))
print("RESULT" + json.dumps(out, default=str))
'''

app = modal.App(APP_NAME)
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([]).env({"HF_HOME": f"{MOUNT}/hf", "HF_HUB_OFFLINE": "1"})
         .add_local_dir(REPO / "halo", "/newcode/halo", ignore=["__pycache__"]).add_local_dir(REPO / "scripts" / "training", "/newcode/scripts/training", ignore=["__pycache__"]))
volume = modal.Volume.from_name("halo-runs", version=2)


@app.function(image=image, cpu=4, volumes={MOUNT: volume}, timeout=10 * 60, retries=0)
def check(rows: list[dict]) -> dict:
    out = {}
    for label, root in (("image", "/workspace"), ("checkout", "/newcode")):
        done = subprocess.run(["python", "-c", RENDER, json.dumps(rows), json.dumps(list(FILES)), MODEL, REVISION], cwd=root, env={**__import__("os").environ, "PYTHONPATH": root},
                              capture_output=True, text=True)
        line = next((ln for ln in done.stdout.splitlines() if ln.startswith("RESULT")), None)
        out[label] = json.loads(line[6:]) if line else dict(error=done.stderr[-3000:])
    return out


@app.local_entrypoint()
def main(data: str, out: str, rows: int = 3):
    first = [json.loads(line) for line in Path(data).read_text().splitlines()[:rows]]
    result = check.spawn(first).get(timeout=12 * 60)
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    a, b = result["image"], result["checkout"]
    if "error" in a or "error" in b:
        print(json.dumps({k: v.get("error", "ok")[-1500:] for k, v in result.items()}, indent=1))
        return
    print(json.dumps(dict(image_code=a["halo_file"], checkout_code=b["halo_file"], span_bounds_image=a["span_bounds"], span_bounds_checkout=b["span_bounds"],
                          rows=[dict(text_equal=x["text"] == y["text"], input_ids_equal=x["input_ids"] == y["input_ids"], labels_equal=x["labels"] == y["labels"], tokens=len(x["input_ids"]),
                                     trained_tokens=sum(v != -100 for v in x["labels"])) for x, y in zip(a["rows"], b["rows"])],
                          files={f: dict(image=a["sha256"][f][:12], checkout=b["sha256"][f][:12], same=a["sha256"][f] == b["sha256"][f]) for f in FILES}), indent=1))
