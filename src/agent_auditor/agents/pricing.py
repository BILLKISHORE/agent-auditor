"""Adaption inference prices in credits per 1M tokens (input, output), from
docs.adaptionlabs.ai/inference-stacks/models on 2026-12-17."""

PRICES: dict[str, tuple[float, float]] = {
    "deepseek-v4.1-flash-1017": (0.30, 1.20),
    "gemma-4-31b-it": (0.09, 0.34),
    "qwen3.8-27b": (0.039, 1.25),
    "glm-5.2": (1.40, 4.40),
    "qwen3.5-397b": (0.55, 3.50),
    "gemma-4-26b-a4b-it": (0.077, 0.26),
    "glm-5.3-flash": (0.15, 0.50),
    "nemotron-SEA-LION-v4.8-120b-a12b": (0.08, 0.45),
    "qwen-SEA-LION-v5-397b-a17b-plus": (0.55, 3.50),
}


def estimate_credits(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000
