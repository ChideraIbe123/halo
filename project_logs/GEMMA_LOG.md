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

None yet.

## Evals

None yet.

## Baselines

- Template (rl-gym noun table, `scenespec/template.py`), pilot `pilot_v0`, sizes `sizes_pilot_v0`, checker stages
  1 to 3, 2026-12-01: 3 of 20 pass. Stage 1: 20. Stage 2: 3. Stage 3: 3 of the 3 that reached it. Unseen object
  1 of 8, unseen pair 0 of 4. 14 of the 20 tasks can pass stage 2 at all with today's references. Results in
  `scenespec/results/pilot_v0_template.json`.
- Base Gemma one try, base Gemma best of k: not measured yet.

## Failures and dead ends

None yet.

## Models that generated training data

None yet. Recorded here as `service: model` when a teacher is used.
