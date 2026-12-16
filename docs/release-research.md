# Release and local inference research, 2026-12-17

From docs and source, not yet run end to end.

See the chat report; this file mirrors it.
- Versions: transformers 5.27.1 (qwen3_5 since v5.2.0), mlx-lm 0.32.2 (qwen3_5 since v0.30.7), peft 0.22.0, huggingface_hub 2.7.0, kagglehub 1.0.3, datasets 5.2.0, llama-cpp-python 0.3.38.
- mlx-lm cannot load PEFT adapters (load_adapters needs fine_tune_type/num_layers/lora_parameters + adapters.safetensors; issue ml-explore/mlx-lm#1119 closed unimplemented).
- Path: PEFT merge_and_unload -> mlx_lm.convert. Untested end to end (smoke test stalled on weight download).
- Free Gradio/Docker CPU Spaces now need a paid plan; free accounts can host 2 ZeroGPU Spaces.
- Kaggle framework slugs: transformers, gguf, other (no mlx).
