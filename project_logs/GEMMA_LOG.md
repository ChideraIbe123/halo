# Gemma log

Track: ft-gemma. Model: `google/gemma-4-26B-A4B-it`. Nothing below has been run unless an entry says so.

## Research notes (read from the repo on 2026-12-01, not run)

- The only Gemma with example configs is Gemma 4 26B-A4B (`google/gemma-4-26B-A4B-it`, class
  `Gemma4ForConditionalGeneration`, 30 expert-parallel layers). `agent-docs/models/gemma4.md`.
- Supported parallelism: EP and ETP. Refused: TP, CP, PP, `text_only_model`, `padding_free`,
  `fp32_non_ep_params: true` under EP. Use `moe_balancing: none`. `agent-docs/models/gemma4.md`.
- Attention: `attn_implementation: sdpa` (head dim 512, no FlashAttention). `packing: true` is fine.
- Chat template for SFT: `assistant_message_template: "<|turn>model\n"`, `pad_token: <pad>`, the tokenizer's own
  template. Thinking is on unless `enable_thinking: false`.
- Memory figures in the doc: full SFT at EP2 on 2x B300 peaked at about 225 to 238 GiB at 16k tokens. DPO and SMPO
  at EP=8 and 4k tokens reserved 47 and 62 GiB per GPU with gradient checkpointing. No figure for LoRA at EP=1.
- LoRA: attention LoRA adapts the language model only; the vision tower's layers are excluded with a warning.
- SFT example: `examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml`. Full fine-tune, `expert_parallel_size: 8`,
  `use_peft: false`, `max_length: 32768`, `learning_rate: 5.0e-06`, `conversation_field: messages`.
- There is no Gemma SFT LoRA config. The LoRA keys Halo accepts for Gemma are in
  `examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-code-contests-lora-ep1.yaml`: `expert_parallel_size: 1`,
  `use_peft: true`, `lora_r: 64`, `lora_alpha: 128`, `lora_target_modules: [q_proj, k_proj, v_proj, o_proj]`.
- SFT accepts PEFT keys for other families (for example `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml`), and
  `human-docs/modal.md` shows `wh.InlineConfig` with `use_peft`, `lora_r: 64`, `lora_alpha: 128`. LoRA recipes use
  a learning rate of `1e-4` (`human-docs/training-methods/sft.md`).
- SFT data rows: `{"prompt": [{"role": "user", ...}, {"role": "assistant", ...}]}` under `conversation_field`
  (default `prompt`). A row longer than `max_length` is dropped, not truncated.
- Offline GRPO example: `examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-gsm8k.yaml` (EP=8,
  `use_peft: false`). Rows: `{"prompt": [...], "completions": [[{assistant}], ...], "rewards": [...]}`. Text only.
  One completion is one assistant turn, not a multi-turn transcript.
- Modal: jobs run the Halo 1.3.0 inside the image at `/workspace`, not this checkout. Image for H100 and H200:
  `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. `human-docs/modal.md`.
- Eval: Halo has no ready-made `eval_command`. `scripts/environments/inference/eval_env.py` needs a served
  OpenAI-compatible endpoint and has no `--seed` flag. We write our own.
- MuJoCo is in neither `pyproject.toml` nor `uv.lock`. pydantic is a direct dependency; numpy is only in `uv.lock`.

## Plan (untested)

SFT with attention LoRA on one H200: the SFT example plus the LoRA overrides above at `expert_parallel_size: 1`.
This combination has no config in the repo. Whether it fits in memory on one H200 is unknown.

## Configs tried

None yet.

## Training and inference runs

### 2026-12-01, `gemma-base-pilot-v0`, inference

- Model `google/gemma-4-26B-A4B-it`, revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, bf16, plain
  `transformers` (`AutoModelForImageTextToText`, `attn_implementation="sdpa"`, `enable_thinking=False`).
- Hardware: one H200 on Modal. The 26B model loads on one H200: 51.6 GB after load, 52.9 GB peak allocated.
- Load time 38.6 s from the volume. Generation 244.7 s for 20 prompts x (1 greedy + 5 samples), 14,236 new
  tokens. Prompts are 455 to 461 tokens.
- Sampling: temperature 0.8, top_p 0.95, 256 new tokens, seed 0. Dataset: `pilot_v0`. Prompt: `scenespec/prompt.py`.
- Cost: about 0.40 dollars (estimate). Details in MODAL_LOG.md.

## Evals

None yet.

## Baselines

Pilot `pilot_v0` (20 tasks), checker references `sizes_pilot_v0` after the second scrape, checker stages 1 to 3,
2026-12-01. 5 of the 20 tasks are unsupported and not scored (1 object too wide for the gripper, 1 thinner than
the 5 mm minimum, 3 with no size reference), leaving 15.

| Method | Scored | Stage 1 | Stage 2 | Stage 3 | Seen object | Unseen object | Unseen pair |
|---|---|---|---|---|---|---|---|
| Template (`scenespec/template.py`) | 15 | 15 | 3 | 3 | 2 of 7 | 1 of 5 | 0 of 3 |
| Real-size lookup (`scenespec/lookup.py`, table `sizes_teacher_pilot_v0`) | 15 | 15 | 3 | 3 | 2 of 7 | 1 of 5 | 0 of 3 |

- Results: `scenespec/results/pilot_v0_template.json`, `scenespec/results/pilot_v0_lookup.json`.
- The lookup's table has only 7 object names and several weak values, so this is a weak lookup, not evidence
  that lookups are weak. See NOTES.md.
- Base Gemma was scored on stages 1 and 2 only (stage 3 not run on its outputs yet):

| Method | Scored | Stage 1 | Stage 2 | Seen object | Unseen object | Unseen pair |
|---|---|---|---|---|---|---|
| Base Gemma, one try (greedy) | 15 | 14 | 2 | 0 of 7 | 2 of 5 | 0 of 3 |
| Base Gemma, best of 5 samples | 15 | 14 | 3 | 1 of 7 | 2 of 5 | 0 of 3 |

- Results: `scenespec/results/pilot_v0_gemma_base_greedy.json`, `pilot_v0_gemma_base_best_of_k.json`. Each failed
  task records the model's sizes beside the reference range (`against_reference`).
- Greedy stage 2 checks, of the 14 that parsed: object fits target 10, not in goal at start 12, object size
  plausible 9, target size plausible 8.
- The one stage 1 failure: `"shape": "sphere"` for the ball.
- Sampling adds little: 2 tasks pass on all 5 samples, 1 on 1 of 5, 12 on none.

### Teacher on the pilot, and the training-set lookup (2026-12-01, stages 1 and 2, 14 scored tasks)

| Method | Stage 1 | Stage 2 | Seen object | Unseen object | Unseen pair |
|---|---|---|---|---|---|
| `openai: gpt-6.2-sol`, one try | 14 | 8 | 2 of 6 | 4 of 5 | 2 of 3 |
| `openai: gpt-6.2-sol`, best of 5 | 14 | 7 | 2 of 6 | 3 of 5 | 2 of 3 |
| `openai: gpt-6.2-astra`, one try | 14 | 4 | 1 of 6 | 2 of 5 | 1 of 3 |
| `openai: gpt-6.2-astra`, best of 5 | 14 | 5 | 1 of 6 | 3 of 5 | 1 of 3 |
| Training-set lookup (`sft_smoke_v0_lookup.json`), stage 3 also run | 14 | 5 | 4 of 6 | 1 of 5 | 0 of 3 |

- Same prompt and schema as base Gemma, sampling at the model's defaults. "One try" is the first answer; "best of
  5" is five further independent answers, so the two rows use different answers.
- Best of 5 scored below one try for sol (7 against 8). This is not a temperature effect: no temperature was
  set for either row, both use the model's default sampling. The cause is that the rows use different answers.
  "One try" is a sixth, separate answer, not one of the five. Task 06 (salt cellar in pot) passed on that one
  answer and on 0 of the 5 others, so its one-try pass was a lucky draw. Task 11 passed on 3 of 5. The other
  tasks passed on all 5 or none. A like-for-like comparison would take the first of the same five answers:
  measured, that gives 6 for one try and 7 for best of 5, so sampling adds one task for this model.
- Both teachers pass `object_fits_target` and `not_in_goal_at_start` on all 14. Their failures are all size
  plausibility. Astra more often shrinks the object or widens the mug to make things fit.
- Cost: sol 0.26 dollars, astra 0.86 dollars for 120 calls each (from reported token usage at 2/10 and 8/40
  dollars per million tokens, prices read from a web search on 2026-12-01).
- Results: `scenespec/results/pilot_v0_teacher_*.json`, `pilot_v0_train_lookup.json`. The scraped-table lookup
  result was removed; the training-set lookup replaces it.
- With the lid task now unsupported, the earlier rows on 14 tasks are: template 3 (seen 2 of 6, unseen object 1
  of 5, unseen pair 0 of 3), base Gemma one try 2 (0, 2, 0), base Gemma best of 5: 3 (1, 2, 0).

### Rescore against the reviewed references (2026-12-01, `sizes_v1_reviewed`, 16 scored pilot tasks, stages 1 to 3)

| Method | Passed of 16 | Seen object | Unseen object | Unseen pair |
|---|---|---|---|---|
| Template | 5 | 2 of 6 | 2 of 6 | 1 of 4 |
| Training-set lookup (`sft_smoke_v1_lookup.json`) | 11 | 6 of 6 | 2 of 6 | 3 of 4 |
| Base Gemma, one try | 7 | 1 of 6 | 4 of 6 | 2 of 4 |
| Base Gemma, best of 5 | 9 | 3 of 6 | 4 of 6 | 2 of 4 |
| `openai: gpt-6.2-sol`, one try | 12 | 4 of 6 | 5 of 6 | 3 of 4 |
| `openai: gpt-6.2-sol`, best of 5 | 13 | 4 of 6 | 5 of 6 | 4 of 4 |
| `openai: gpt-6.2-astra`, one try | 12 | 4 of 6 | 5 of 6 | 3 of 4 |
| `openai: gpt-6.2-astra`, best of 5 | 12 | 4 of 6 | 5 of 6 | 3 of 4 |

- No new model calls: these are the saved outputs. These numbers supersede the tables above, which used the
  pilot references. Files: `scenespec/results/pilot_v1refs_*.json`.
- Teacher data re-verified: 163 of the 200 training tasks keep a spec (`scenespec/data/sft_smoke_v1.jsonl`).

## SFT smoke test

### 2026-12-01, `gemma-sft-smoke-v0`: Halo SFT with attention LoRA on one H200 works

- Script `scenespec/cloud/gemma_sft_smoke.py`, launched with `wh.sft(wh.InlineConfig(...))`. Halo 1.3.0 in the
  image. Model `google/gemma-4-26B-A4B-it`.
- Config (all keys accepted): `expert_parallel_size: 1`, `use_peft: true`, `lora_r: 64`, `lora_alpha: 128`,
  `lora_target_modules: [q_proj, k_proj, v_proj, o_proj]`, `attn_implementation: sdpa`, `moe_balancing: none`,
  `assistant_message_template: "<|turn>model\\n"`, `pad_token: <pad>`, `learning_rate: 1e-4`,
  `per_device_train_batch_size: 4`, `gradient_accumulation_steps: 1`, `max_steps: 50`, `max_length: 1024`,
  `packing: false`, `save_strategy: no`, `report_to: none`, `seed: 0`.
- Dataset: `scenespec/data/sft_smoke_v0.jsonl`, 88 rows, written into the volume and passed as a local JSONL path.
  Halo accepted it: 88 examples loaded, none dropped by the empty-prompt filter.
- Trainable parameters: 45,957,120 (230 LoRA tensors).
- Peak GPU memory: 55.9 GB used (`nvidia-smi`), of 150 GB.
- Time: 26.3 s for 50 steps, 0.53 s per step on average, about 0.30 s per step once warm. 2.27 epochs over the
  88 rows. 25,172 output tokens seen.
- Loss: 1.315 at step 1, 0.659 at step 2, 0.249 at step 5, 0.167 at step 10, 0.105 at step 25, 0.088 at step 50.
  Mean 0.17. The model is memorising 88 rows; this says the pipeline learns, not that the result is good.
- Cost: about 0.20 dollars (estimate). Details in MODAL_LOG.md.
- Not tested: saving and reloading the adapter, inference with the adapter, and whether the training prompt
  bytes match the inference prompt (`enable_thinking=False` at inference, Halo's SFT template at training).

## Inference script

- `scenespec/cloud/gemma_infer.py`, Modal app `gemma-base-pilot-v0`: base `google/gemma-4-26B-A4B-it` on one
  H200, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, plain `transformers` text generation in bf16 with
  `attn_implementation="sdpa"` and `enable_thinking=False`. One greedy answer plus 5 samples per task
  (temperature 0.8, top_p 0.95, 256 new tokens). Reports download, load and generation time, and peak GPU memory.
  A separate CPU function downloads the weights first.
- Both assumptions held on the first run: `AutoModelForImageTextToText` loads the model for text-only use, and
  the chat template accepts `enable_thinking`.
- Prompt: `scenespec/prompt.py`, one user turn that states the task, the contract, the JSON keys and the bounds.

## Failures and dead ends

None yet.

## Models that generated training data

- `openai: gpt-6.2-sol`. 200 training tasks (`train_sample_v0`), 5 answers each, no size hints, 2026-12-01.
  88 tasks kept after checker stages 1 to 3 (380 of 1,000 answers passed). Cost 2.24 dollars.
  Output: `scenespec/data/sft_smoke_v0.jsonl` (Halo SFT rows), `sft_smoke_v0_verified.jsonl`.
  This is a smoke-test set, not the training set.
