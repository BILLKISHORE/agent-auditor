"""Run an auditor locally with mlx-lm: the untuned base model, or base plus the trained
adapter (converted with local.convert). Greedy decoding, thinking disabled to match how
the training rows were formatted."""

import threading
from pathlib import Path
from typing import Any

from agent_auditor.schemas.records import RunRecord

DEFAULT_MAX_TOKENS = 1_024


FIRST_ADAPTER_DIR = "adapter-mlx"


def _adapter_label(adapter_path: str) -> str:
    """Predictions are cached per predictor name, so two adapters must never share one.
    The first adapter's directory keeps its original label so its reports stay valid."""
    name = Path(adapter_path).name
    return "adapter" if name == FIRST_ADAPTER_DIR else name


class MLXPredictor:
    def __init__(
        self, model_path: str, adapter_path: str | None = None, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> None:
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.max_tokens = max_tokens
        base = Path(model_path).name or model_path
        self.name = f"local-{base}" + (f"+{_adapter_label(adapter_path)}" if adapter_path else "")
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = threading.Lock()  # one generation at a time on one GPU

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from mlx_lm import load

            self._model, self._tokenizer = load(self.model_path, adapter_path=self.adapter_path)

    def format_prompt(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        return self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )

    def predict(self, prompt: str, run: RunRecord) -> str:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        with self._lock:
            self._ensure_loaded()
            return generate(
                self._model,
                self._tokenizer,
                prompt=self.format_prompt(prompt),
                max_tokens=self.max_tokens,
                sampler=make_sampler(temp=0.0),
            )


def from_spec(spec: str) -> MLXPredictor:
    """`local:<model path or repo>` or `local:<model>@<mlx adapter dir>`."""
    body = spec.removeprefix("local:")
    model, _, adapter = body.partition("@")
    return MLXPredictor(model, adapter or None)
