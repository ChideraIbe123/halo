"""Fallback launcher: ONE run of the eval command (scenespec/eval.py) on Hugging Face Jobs, for when Modal credit is
not there. Written from human-docs/huggingface-jobs.md. It has never been launched.

By default it only stages the files and prints the `hf jobs run --dry-run` command, which submits nothing and
costs nothing. `--submit` prints the real command with `--detach`; this script itself never runs `hf`.

    python -m scenespec.cloud.hf_job_eval --data scenespec/data/dev_v0.jsonl --name eval-dev-v3 \
        --adapter Chidera123/scenespec-gemma4-26b-a4b-lora-v3 --bucket <user>/halo-runs

Before a real launch (each point is from the Halo doc, or is marked as not checked):
- Needs huggingface_hub 1.8.0 or newer, `hf auth login` with a token that has job.write, and a Pro, Team or
  Enterprise plan with compute billing on. It costs money: run `hf jobs hardware` for the h200 price and ask the
  participant first.
- Needs a PRIVATE bucket for the model cache and the result: `hf buckets create halo-runs --private`.
- The checkout is passed with `-v <staged folder>:/checkout:ro`. The Hugging Face docs say such a folder is synced
  to the account's private jobs-artifacts bucket (the participant's reading, 2026-12-02). The frozen test set and
  the results folder are never staged. Keep the project idea out of the job name.
- The base model is gated: the job gets HF_TOKEN as a secret, and the same token reads a private adapter repo.
- The job runs the Halo image's Python; the eval command uses none of Halo's training code.
"""
import argparse
import shlex
import shutil
import tempfile
from pathlib import Path

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
REPO = Path(__file__).resolve().parents[2]
NEVER_STAGED = ("*heldout_v1*", "*heldout_v2*", "heldout_rare*", "mesh*", "freeze_fresh_v0.py", "size_queries_test_v0.json", "media", "rl_pool*", "test_v0.jsonl", "test_views_v0.json", "fresh_v0.jsonl", "fresh_v0_names.json", "fresh_v0_evidence.json", "fresh_v0_review.csv", "sizes_fresh_v0_reviewed.json", "broad_v10_names.json", "sizes_v3_test_reviewed.json", "sizes_test_v0_review.csv", "sizes_test_v0_sources.csv")


def stage(folder):
    """Copy scenespec/ into `folder` without results, caches and anything of the frozen test set."""
    target = Path(folder) / "scenespec"
    shutil.copytree(REPO / "scenespec", target, ignore=shutil.ignore_patterns("results", "__pycache__", "*.pyc", *NEVER_STAGED))
    return target.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="task file inside the checkout, for example scenespec/data/dev_v0.jsonl")
    ap.add_argument("--name", required=True, help="job name and result file name")
    ap.add_argument("--bucket", required=True, help="<user>/<bucket>: a private bucket for the model cache and the result")
    ap.add_argument("--adapter", default="", help="LoRA adapter: a Hub repo id; empty scores the base model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--two_pass", action="store_true")
    ap.add_argument("--sizes", default="", help="reference file inside the checkout, when not the default")
    ap.add_argument("--timeout", default="30m")
    ap.add_argument("--submit", action="store_true", help="print the real command (--detach) instead of the dry run")
    args = ap.parse_args()
    if any(name in args.data for name in NEVER_STAGED):
        raise SystemExit("the frozen test set is not scored from here")
    staged = stage(tempfile.mkdtemp(prefix="scenespec_hf_job_"))
    inner = ["python", "-m", "scenespec.eval", "--data", args.data, "--seed", str(args.seed), "--bootstrap_mujoco", "--out", f"/outputs/results/{args.name}.json"]
    inner += (["--adapter", args.adapter] if args.adapter else []) + (["--two_pass"] if args.two_pass else []) + (["--sizes", args.sizes] if args.sizes else [])
    script = f"mkdir -p /outputs/results /outputs/hf && cd /checkout && {shlex.join(inner)}"
    command = ["hf", "jobs", "run", "--detach" if args.submit else "--dry-run", "--name", args.name, "--flavor", "h200", "--timeout", args.timeout, "--secrets", "HF_TOKEN",
               "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "-e", "HF_HOME=/outputs/hf", "-v", f"{staged}:/checkout:ro", "-v", f"hf://buckets/{args.bucket}:/outputs",
               IMAGE, "--", "bash", "-lc", script]
    print(f"staged checkout: {staged}  ({sum(1 for _ in staged.rglob('*') if _.is_file())} files, no test set, no results)")
    print("run this yourself, after reading the notes at the top of this file:\n")
    print("  " + shlex.join(command))
    print(f"\nthen: hf jobs logs <job_id>   and the result lands in the bucket at results/{args.name}.json")


if __name__ == "__main__":
    main()
