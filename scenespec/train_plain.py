"""Halo SFT with attention LoRA for Gemma 4 on this machine's GPU, through whitehalo, with the settings of the Modal
runs (scenespec/cloud/gemma_sft.py). Plain Python for a job that runs inside the Halo image, where whitehalo runs
the Halo at /workspace.

    python -m scenespec.train_plain --data <rows.jsonl> --name <run> --out_dir <folder> --report <report.json> [--epochs 2]
"""
import argparse
import json
import os
import re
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
    import whitehalo as wh      # noqa: PLC0415 - installed in the job

    data, output = str(ensure(Path(args.data).resolve())), Path(args.out_dir) / args.name          # a training set kept out of git is downloaded
    rows = sum(1 for line in Path(data).read_text().splitlines() if line.strip())
    os.chdir("/workspace")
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
    config = wh.InlineConfig(model_name_or_path=MODEL, output_dir=output, dataset=(data,), extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in entries.items()))
    start = time.time()
    result = wh.sft(config)
    seconds = time.time() - start
    log = output / "log" / "run.log"
    text = log.read_text(errors="ignore") if log.exists() else ""
    find = lambda pattern: (re.search(pattern, text) or [None, None])[1]      # noqa: E731
    adapters = sorted(str(p.parent) for p in output.rglob("adapter_model.safetensors"))
    report = dict(run=args.name, model=MODEL, returncode=result.returncode, seconds=round(seconds, 1), rows=rows, config=entries, adapter=adapters[-1] if adapters else None,
                  trainable_parameters=find(r"Number of trainable parameters = ([\d,]+)"), lora_excluded=find(r"Excluded (\d+ of \d+) lora_target_modules"),
                  peft_tensors=find(r"Aligned (\d+) trainable PEFT param tensors"))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report))
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
