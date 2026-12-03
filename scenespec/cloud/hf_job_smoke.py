"""Smoke test for Hugging Face Jobs: one short h200 job on the Halo image that loads the base model and writes one
answer. It prints the commands; it never runs `hf` itself. The job name and the prompt say nothing about the project.

    python -m scenespec.cloud.hf_job_smoke --bucket <user>/<private bucket>

Cost: h200 is 5.00 dollars an hour (0.0833 a minute, `hf jobs hardware`, 2026-12-02). The 12-minute timeout caps the
job at 1.00 dollar. The weights are downloaded to the job's own disk, not to the bucket; only the answer is kept.
"""
import argparse
import shlex

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL, REVISION = "google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
SCRIPT = f"""
import json, time, torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForImageTextToText, AutoTokenizer
start = time.time()
path = snapshot_download("{MODEL}", revision="{REVISION}")
downloaded = time.time()
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map={{"": 0}}, attn_implementation="sdpa")
loaded = time.time()
encoded = tokenizer.apply_chat_template([{{"role": "user", "content": "Reply with the one word: ready"}}], add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to(model.device)
with torch.inference_mode():
    row = model.generate(**encoded, max_new_tokens=8, do_sample=False)
answer = tokenizer.decode(row[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
report = dict(answer=answer, gpu=torch.cuda.get_device_name(0), download_s=round(downloaded - start, 1), load_s=round(loaded - downloaded, 1), total_s=round(time.time() - start, 1),
              gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), torch=torch.__version__)
import os; os.makedirs("/outputs/smoke", exist_ok=True)
open("/outputs/smoke/answer.json", "w").write(json.dumps(report))
print(json.dumps(report))
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", required=True, help="<user>/<bucket>: a PRIVATE bucket for the answer")
    args = ap.parse_args()
    name = args.bucket.split("/", 1)[1]
    job = ["hf", "jobs", "run", "--detach", "--name", "smoke-h200", "--flavor", "h200", "--timeout", "12m", "--secrets", "HF_TOKEN", "-e", "HF_HOME=/tmp/hf",
           "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "-v", f"hf://buckets/{args.bucket}:/outputs", IMAGE, "--", "python", "-c", SCRIPT]
    print(f"hf buckets create {name} --private\n")
    print(shlex.join(job))
    print("\nthen: hf jobs logs <job_id>   hf jobs inspect <job_id>")


if __name__ == "__main__":
    main()
