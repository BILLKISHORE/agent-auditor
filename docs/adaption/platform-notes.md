# Adaption platform notes

Checked on 2026-12-17 with the `adaption` Python SDK 0.21.0 and read-only list calls. Raw snapshot: `models-2026-12-17.json`.

## Trainable base models (AutoScientist and fine-tuning)

| Model | Size | Context | Methods | LoRA / full | Trains with reasoning |
|---|---|---|---|---|---|
| Qwen/Qwen3.5-2B | 2B | 262k | sft, dpo | both | yes |
| Qwen/Qwen3.5-4B | 4B | 262k | sft, dpo | both | yes |
| Qwen/Qwen3.5-9B | 9B | 262k | sft, dpo | LoRA | no |
| Qwen/Qwen3.6-27B | 27B | 262k | sft, dpo | both | yes |
| Qwen/Qwen3.6-35B-A3B | 35B (3B active) | 262k | sft, dpo | LoRA | yes |
| openai/gpt-oss-20b | 20B | 131k | sft, dpo | LoRA | yes |
| google/gemma-4-31B-it | 31B | 262k | sft, dpo | both | yes |

The list also has larger models (Qwen3.5-122B, gpt-oss-120b, Nemotron 120B, Llama 3.3 70B, Llama 4 Scout).

## Hosted inference models (Responses API)

`qwen3.5-397b`, `glm-5.2`, `deepseek-v4.1-flash-1017`, `qwen4-35b-a3b`, `gemma-4-31b-it` and others. These can serve as the frontier-judge baseline, and as extra agent models, without a second vendor.

## What this means for the build

- Base model: Qwen/Qwen3.5-9B with LoRA. It is the strongest small model, runs on a laptop, and has 262k context, so the 24k-char render budget is far below the limit. Qwen3.5-4B is the fallback and supports full fine-tuning.
- Upload with `processing_mode: "raw"` and `column_mapping: {prompt, completion}`. Raw mode skips augmentation, so the environment labels reach training unchanged. Adapt mode rewrites completions, which would corrupt step-level evidence.
- AutoScientist reports a win rate against the base model. That is the platform's own metric. Our per-type precision and recall on held-out families stays the headline result.
- `training_method: "alignment"` takes chosen / rejected pairs. A v2 could pair a correct audit with one that misses a flag.
- `estimate: true` (returns a credit cost without starting a run) exists only on `datasets.extend_trajectories`. AutoScientist has no cost field in the SDK, so its pricing is still unknown. Check the docs or dashboard before the first run.
- Raw mode skips the adaptation pipeline, but judges score use of Adaptive Data. Use it where it cannot touch labels: Expand or translate on a copy, and Visualize.
- Visualize is not an SDK resource. Find how it is reached (dashboard or MCP tool) before step 6.
- AutoScientist holds out part of the upload for its own evaluation. Never upload the held-out family or held-out agent split.
- Read `autoscientist.download` and `datasets.get_export_links` before fixing the base model, because the HF and Kaggle release depends on what can be exported.
- `context_length` may not be the training maximum. Check the `recommend_hyperparams` response for the real sequence length.
- No dataset exists in the account yet.
