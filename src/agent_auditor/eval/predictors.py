"""Things that read an audit prompt (and the run) and return a raw reply."""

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
    """A hosted LLM given the exact same prompt as the trained auditor (zero-shot)."""

    def __init__(self, client: Any, model: str, max_tokens: int = 2_048) -> None:
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"judge-{model}"

    def predict(self, prompt: str, run: RunRecord) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=self.max_tokens,
        )
        data = response if isinstance(response, dict) else response.to_dict()
        return ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
