# Track scout (2026-12-04). Read from files only; nothing trained, nothing run on a GPU

Internal note. Every figure names its file, or is marked "estimate" with its basis. Not merged: upstream paths are
the same in our checkout unless marked `halo/competition`.

## Our own Gemma run, the basis for every estimate

| Fact | Value | Source |
|---|---|---|
| v3u rows, epochs, steps | 7,767 rows, 2 epochs, 3,884 steps at batch 4 | `scenespec/results/gemma_sft_v3u_training_record.json`, `scenespec/configs/gemma4-26b-a4b-sft-lora.yaml` |
| Training wall time, one H200 | 1,349.7 s; the step loop is 19 min 27 s (1,167 s, 3.33 steps/s); the other 183 s are load, data map and save | `scenespec/results/hf/d_train.json`, `d_train.log` line 15241 |
| Row length | 1,627 characters mean, 1,698 max (prompt plus answer) | counted from `scenespec/data/sft_v3u.jsonl` |
| Tokens trained | about 7.0 M (estimate: 450 tokens a row, 4 characters a token, 2 epochs), so about 6.0k tokens/s | estimate from the two rows above |
| Training peak memory | 56,018 MiB used (v2 and v3, same settings; not recorded for v3u) | `scenespec/results/gemma_sft_v2_training_record.json`, `_v3_` |
| Dev answers, 257 tasks, batch 8, 256 new tokens | load 65 to 79 s, generate 261 to 314 s, peak 53.8 GB | `scenespec/results/hf/x_ac_dev.json`, `x_ac_dev_half_scale0.5.json`, `d_dev.json` |
| Thinking on, 157 tasks, batch 16, 1,536 tokens | generate 974.6 s, peak 94.3 GB | `scenespec/results/hf/t_think.json` |
| Eval command with the self-splice, 257 tasks | job running 654 s, 0.91 dollars | `project_logs/HUGGINGFACE_LOG.md`, `eval-aa` |
| Trainable | 45,957,120 parameters, 108 of 223 modules excluded, 230 PEFT tensors | `scenespec/results/hf/d_train.json` |
| Price | 5.00 dollars per H200 hour | `project_logs/HUGGINGFACE_LOG.md` |

Gemma itself, train on v3u and score dev with the self-splice: about 2,000 s, 2.80 dollars (1,350 + 654 s).

## 6a. Same method on a second model

Cost = train on the 7,767 v3u rows for 2 epochs (about 7.0 M tokens) plus two passes over the 257 dev tasks
(strength 1.0 and 0.5) and the CPU scoring. All costs are estimates: recipe throughput from the cited file, scaled
to our tokens, at 5 dollars per H200 hour. None of these models has been loaded by us. Each also needs its own chat
template settings (`assistant_message_template`) and a check that LoRA scaling at 0.5 works in `infer_plain.py`.

| Track | Model with a ready LoRA recipe | Size | GPU the recipe needs | Recipe throughput | Estimated cost |
|---|---|---|---|---|---|
| `ft-mistral` | Ministral 3 14B: `examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml`. Ministral 3 8B has only a full fine-tune recipe (`ministral3-8b-ultrachat-full.yaml`); the 14B LoRA target pattern names the same text tower modules | 8B: 8.92 B parameters (`agent-docs/models/ministral3.md`), about 18 GB in bf16 (computed) | Recipe: 8x H200 under FSDP2, 64.6 GiB reserved at batch 4 x 4,096 tokens. One H200 at our 1,024 tokens is an estimate, not measured | 14B LoRA 2,808 tok/s per GPU (FA3); 8B full 4,172 | 8B: about 2,300 s, **3.20 dollars**. 14B: about 3,200 s, 4.40 dollars |
| `ft-inkling` | Inkling-2-Mini: `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` (r16, attention only, experts frozen) | 52.8 GB in bf16 after dequantizing | One GPU; measured on one H200 capped at 94 GiB: 84.2 GiB peak at 16 packed rows of 8,192 tokens | about 2.6k tok/s (16 x 8,192 tokens in about 50 s a step, computed) | about 3,600 s, **5.00 dollars** |
| `ft-meta` | Muse Glimmer 30B: `examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml` (Apache-2.0, not gated, `agent-docs/models/muse-glimmer.md`) | about 60 GB in bf16 | One GPU "with room for 60 GB of weights (B200/B300)"; 89.8 GiB peak on one B300. Not measured on H200 (141 GB) | 2,505 tok/s on one B300 | about 3,700 s, **5.15 dollars** if it runs on one H200 |
| `ft-meta` | Muse Spark Open: `examples/sft/muse_spark/muse-spark-open-ep8-lora.yaml` | 816 B parameters, 1,644 GB download (`README.md`) | 8x B300 | not used | out of reach |
| `ft-gpt-oss` | gpt-oss-20b: **no SFT LoRA recipe.** SFT recipes are full fine-tunes at EP on 8 GPUs or several nodes (`examples/sft/gptoss/`). LoRA exists for GRPO (`examples/grpo/environmental/gptoss/vllm/gptoss-20b-code-contests-lora-ep1.yaml`, 4 training GPUs) and DPO (`scripts/benchmarks/reference/configs/gpt-oss-20b-dpo-lora-ep8.yaml`) | 20B; bf16 mirror `unsloth/gpt-oss-20b-BF16` | One-GPU SFT LoRA not documented. A whole-model load of the original release dequantizes MXFP4 itself (about 855 s at EP8, `agent-docs/models/gpt-oss.md` line 84) | none for this setup | unknown; 3 to 5 dollars if it fits one H200 like Gemma (guess), plus work on the harmony template and sinks policy |
| `ft-nemotron` | Nemotron 3.5 Lightning: `examples/sft/nemotron_h/nemotron-3.5-lightning-ep8-lora.yaml` | 31.6 B parameters | 8x H200 at EP8, 55.6 GiB reserved on rank 0; each save is a merged checkpoint of about 59 GiB | 6,870 tok/s per GPU | 8 GPUs for about 15 minutes with load and save (estimate), about 10 dollars, plus about 1 dollar of one-GPU scoring. Needs an 8-GPU node |
| `ft-mistral` | Mistral Small 4 119B: `examples/sft/mistral4/mistral-small-4-119b-ultrachat-ep.yaml` (EP, no LoRA recipe) | 119 B; 242 GB download, 450 GiB disk to convert (`README.md`) | 8 GPUs | not used | out of reach |

**Cheapest two: Ministral 3 8B (`ft-mistral`, about 3.20 dollars) and Inkling-2-Mini (`ft-inkling`, about 5.00
dollars).** Inkling-2-Mini is the only one with a one-GPU LoRA recipe measured on an H200. Muse Glimmer 30B costs
about the same if it runs on an H200, which no file shows.

Open points to settle before any spend: whether the organizers count Ministral 3 as the Mistral track's model (the
README table says only "Mistral", and the optimization rows are Mistral Small 4); the 8B LoRA config is ours to
write from the 14B one; neither model's thinking or template behaviour at inference is known to us.

## 6b. Gemma optimization track (`opt-gemma`)

### What an entry needs (`README.md` "Measuring an optimization", `agent-docs/optimization/reference-benchmarks.md`, `scripts/benchmarks/reference/rows.yaml`, `competition/submission.yaml`)

- **Rows.** `gemma4-26b-a4b-*`: `sft-ep8`, `sft-ep2` (full fine-tune, 8 or 2 GPUs), `smpo-ep8`, `dpo-lora-ep8`,
  `reward-ep8`, `embedding-ep8`, `self-distill-ep8`, `offline-grpo-ep8`, and two CPU rows,
  `data-processing-cpu16` and `tokenization-cpu16`. There is no one-GPU Gemma row and no SFT LoRA row.
- **Categories** (`optimization.category`): `data-processing`, `tokenization`, `sft-step-time`, `async-rl`,
  `weight-sync`, `other`. On Gemma: the SFT rows give `sft-step-time`; the other training rows, offline GRPO
  included, give `other`; the CPU rows give their own names. Async RL, weight sync and weight loading on Gemma have
  no row and need a command of our own. Entries are ranked within one category and one GPU type, and the judges
  score how small and modular the change is.
- **How gain is measured.** `compare.py run <row> --base <base_commit>` launches base and head in turn on one node,
  at least 3 repeats a side. A point's speedup is the head's median over the base's; within the noise margin (the
  larger of 1% and four times the repeats' typical deviation) it counts as 1.0. The row's gain is the geometric
  mean over points both sides fit. Every point is reported. A point the base fits and the head does not fails the
  row. `sft-step-time` requires 1k, 2k, 4k, 8k, 16k and 32k tokens, each at batch 1 and at the largest batch that
  fits: 72 measured launches, up to 36 probes, 2 warm-ups. A CPU row is 6 measured launches and 2 warm-ups.
- **What must stay identical.** `batch_digests`: every repeat on both sides trains the same micro-batches (token
  ids, labels, order, row boundaries), bit for bit. `order` and `data`: canonical rows in the base's order.
  `step1_loss`: inside the base's range, widened by 1% or twice the spread. `loss_band`: each later step inside the
  base's band (5% at step 2). `loss_mean`: within 0.5% or the pooled-variance bound. So data is bit-identical and
  losses are held to bands, not bits. CPU rows: one digest per 256 output rows, same tokenizer, sample, 16 workers
  and pinned CPUs, a CPU-seconds limit of 1.05 times the pinned CPUs, and `cold_launches` (the warm-up may not take
  more than 4 times a measured launch). The kit's own files must not differ from the base. A row runs its own config
  on both commits, so a change must be the default or sit behind a `HALO_` environment variable.
- **Manifest.** Sections 1 to 4 and 7; `run.command` is one `compare.py measure <row> --point <seq>x<batch>`.
  Its own branch, manifest and writeup. `base_commit` must hold the kit (ours, `db5cca3f`, does).

### Where our time and memory went (sources in the first table)

- Training: 86% of the wall time is the step loop (1,167 of 1,350 s); 183 s are model load, data map and the save.
- Our rate, about 6.0k tokens/s on one H200 with attention LoRA at 450-token rows and batch 4 (estimate), is about
  half the 11.6k tokens/s per GPU the guide gives for full SFT at EP8 and 4,096 tokens on B300. The setups differ
  in GPU, length and method, so this is not a like-for-like gap.
- Memory: 56.0 GB peak in training and 53.8 GB at inference. Both are close to the bf16 weights; activations at our
  short rows add about 2 GB. Thinking at batch 16 and 1,536 tokens reached 94.3 GB.
- Inference: each dev pass pays 65 to 79 s of load for 261 to 314 s of generation, about 1 s a task at batch 8.
- We have no per-layer or per-kernel profile. Which attention path our runs took (`sdpa` in our config against the
  `sdpa_flex_sliding` path in `agent-docs/models/gemma4.md`) is not in our logs.

### Up to three changes worth trying (nothing written, nothing measured)

1. **A CPU row: `gemma4-26b-a4b-tokenization-cpu16` or `-data-processing-cpu16`.** No GPU, 8 launches of about 40
   s. Recorded base: 4.44 M tokens/s, 23.3 s tokenize stage; 3,639 rows/s, 27.5 s a bake. Measure first: an
   identical-code run on 16 pinned CPUs to see the noise, then a profile of `preparation.py`'s stages (tokenizer
   load, sample load, tokenize, pack, write) to see which holds the time.
2. **`sft-step-time` on `gemma4-26b-a4b-sft-ep2` (2 GPUs).** The global attention layers (head dim 512) run a
   matmul path only while saved scores fit a 2 GiB budget, then fall back to mem-efficient SDPA (6.73 against 19.7
   ms at 4,096 tokens, `agent-docs/models/gemma4.md`). Measure first: a torch profile of one step at 4,096 and
   16,384 tokens for the share of global-layer attention. Cost warning: the full row is 72 launches of 74 s or more
   on 2 GPUs, above 15 dollars at our price (estimate), and the guide's figures are from B300; on H200 more points
   will not fit.
3. **Load time, category `other`, with a command of our own.** A load costs 65 to 79 s in every one of our jobs
   and no row measures weight loading. Measure first: split one load into file read, tensor build and device copy
   from a single timed launch, to see if there is anything to gain before writing a benchmark.

The `optimize` skill in this repo lists levers that did not pay on B300 (fp8 and fp4 compute, the DeepGEMM adapter,
`torch.compile` on EP MoE, master weights under bf16); none is proposed here.
