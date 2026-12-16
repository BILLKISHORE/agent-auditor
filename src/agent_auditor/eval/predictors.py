"""Things that read an audit prompt (and the run) and return a raw reply."""

import threading
from typing import Any, Protocol

from agent_auditor.eval.rules import rule_audit
from agent_auditor.schemas.records import RunRecord


class Predictor(Protocol):
    name: str

    def predict(self, prompt: str, run: RunRecord) -> str: ...


class RulePredictor:
    name = "rules"

    def predict(self, prompt: str, run: RunRecord) -> str:
        return rule_audit(run).model_dump_json(exclude={"claims"})


class ChatJudgePredictor:
    """A hosted LLM given the exact same prompt as the trained auditor (zero-shot).
    Reasoning models spend completion tokens on hidden thinking first, so the budget is
    large; an empty answer raises instead of being scored or cached."""

    def __init__(self, client: Any, model: str, max_tokens: int = 12_000) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"judge-{model}"
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def predict(self, prompt: str, run: RunRecord) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        data = response if isinstance(response, dict) else response.to_dict()
        usage = data.get("usage") or {}
        with self._lock:
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        if not content.strip():
            raise RuntimeError(f"{self.model} returned no answer (budget spent on reasoning?)")
        return content
