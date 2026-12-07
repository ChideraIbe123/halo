"""Halo SFT with attention LoRA for Gemma 4 on this machine's GPU: the fine-tuning run of the submission. Run it inside
the Halo image from the root of the checkout. It creates its own folders, downloads the training set if it is not
on disk (scenespec/large_files.py; no token is needed once the dataset repo is public) and prints where the
adapter was written. With whitehalo installed it launches through whitehalo, as our runs did; without it, it
writes the same keys to a config file and runs Halo's SFT script directly.

    python -m scenespec.train_plain --data scenespec/multi/data/sft_multi_v1.jsonl --tools_field tools --name run-m1 --out_dir /tmp/ckpt --report /tmp/ckpt/run-m1_train.json --epochs 2 --seed 0
    python -m scenespec.eval --data scenespec/data/dev_v0_plus_dev2_v0.jsonl --sizes scenespec/data/sizes_v3_names_reviewed.json --seed 0 --bootstrap_mujoco --adapter <the folder printed> --self_splice --donor_vote
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from scenespec.large_files import ensure

MODEL = "google/gemma-4-26B-A4B-it"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("data", "name", "out_dir", "report"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tools_field", default="", help="column of tool declarations (JSON text), for a set with tool-call rows")
    args = ap.parse_args()
    data, output, report_file = str(ensure(Path(args.data).resolve())), (Path(args.out_dir) / args.name).resolve(), Path(args.report).resolve()          # a training set kept out of git is downloaded
    rows = sum(1 for line in Path(data).read_text().splitlines() if line.strip())
    if output.exists() and any(output.iterdir()):
        sys.exit(f"{output} already holds files, and Halo trains only into an empty folder: give another --name or --out_dir, or remove it")
    work = output.with_name(output.name + "-files")          # beside the output folder, which Halo wants empty
    work.mkdir(parents=True, exist_ok=True)
    for name in ("HALO_SCRATCH", "HALO_DATA_ROOT"):          # Halo wants a scratch folder; any writable one does for this run
        os.environ.setdefault(name, str(work / "scratch"))
    Path(os.environ["HALO_SCRATCH"]).mkdir(parents=True, exist_ok=True)
    halo = next((p for p in (Path("/workspace"), Path(__file__).resolve().parents[1]) if (p / "scripts" / "training" / "sft.py").exists()), None)
    if halo is None:
        sys.exit("no Halo checkout found: run this inside the Halo image (Halo at /workspace) or from the root of a Halo checkout")
    os.chdir(halo)
    entries = dict(
        moe_balancing="none", expert_parallel_size=1, attn_implementation="sdpa", assistant_message_template="<|turn>model\n", pad_token="<pad>",
        use_peft=True, lora_r=64, lora_alpha=128, lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], learning_rate=1.0e-4,
        lr_scheduler_type="cosine", warmup_steps=20, per_device_train_batch_size=4, gradient_accumulation_steps=1, max_length=1024, packing=False,
        logging_steps=1, logging_first_step=True, report_to="none", remove_unused_columns=False, dataloader_num_workers=2, seed=args.seed,
        save_strategy="epoch", save_total_limit=1, save_only_model=True,
    )
    entries.update(dict(max_steps=args.max_steps) if args.max_steps > 0 else dict(num_train_epochs=args.epochs))
    if args.tools_field:
        entries["tools_field"] = args.tools_field
    start = time.time()
    try:
        import whitehalo as wh      # noqa: PLC0415 - optional: installed in our own jobs, absent on a clean Halo image
    except ImportError:
        wh = None
    if wh is not None:
        launcher = "whitehalo"
        config = wh.InlineConfig(model_name_or_path=MODEL, output_dir=output, dataset=(data,), extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in entries.items()))
        returncode = wh.sft(config).returncode
    else:
        launcher = "python scripts/training/sft.py"
        config = work / "config.yaml"          # JSON is YAML
        config.write_text(json.dumps(dict(model_name_or_path=MODEL, output_dir=str(output), dataset=[data], **entries), indent=1) + "\n")
        returncode = subprocess.run([sys.executable, "scripts/training/sft.py", str(config)], check=False).returncode
    seconds = time.time() - start
    log = output / "log" / "run.log"
    text = log.read_text(errors="ignore") if log.exists() else ""
    find = lambda pattern: (re.search(pattern, text) or [None, None])[1]      # noqa: E731
    adapters = sorted(str(p.parent) for p in output.rglob("adapter_model.safetensors"))
    report = dict(run=args.name, model=MODEL, launcher=launcher, returncode=returncode, seconds=round(seconds, 1), rows=rows, config=entries, adapter=adapters[-1] if adapters else None,
                  trainable_parameters=find(r"Number of trainable parameters = ([\d,]+)"), lora_excluded=find(r"Excluded (\d+ of \d+) lora_target_modules"),
                  peft_tensors=find(r"Aligned (\d+) trainable PEFT param tensors"))
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    if adapters and returncode == 0:
        print(f"adapter written to: {adapters[-1]}\nscore it with: python -m scenespec.eval ... --adapter {adapters[-1]}", flush=True)
    raise SystemExit(returncode)


if __name__ == "__main__":
    main()
