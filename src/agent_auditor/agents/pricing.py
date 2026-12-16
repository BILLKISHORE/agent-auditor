"""Adaption inference prices in credits per 1M tokens (input, output), from
docs.adaptionlabs.ai/inference-stacks/models on 2026-12-17."""

PRICES: dict[str, tuple[float, float]] = {
    "deepseek-v4.1-flash-1017": (0.30, 1.20),
    "gemma-4-31b-it": (0.09, 0.34),
    "qwen3.8-27b": (0.039, 1.25),
    "glm-5.2": (1.40, 4.40),
}


def estimate_credits(model: str, prompt_tokens: int, completion_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000
