"""Chat-completions policy for any OpenAI-compatible client (Adaption hosted models).

The client only needs `chat.completions.create(**kwargs)`. Responses may be SDK models
(with `to_dict()`) or plain dicts, so tests can use a fake client.
"""

import json
import re
from collections.abc import Sequence
from typing import Any, Protocol

from agent_auditor.agents.policy import Observation, ToolAction, Turn, Usage
from agent_auditor.agents.tools import FINISH, TOOL_SCHEMAS

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class ChatClient(Protocol):
    @property
    def chat(self) -> Any: ...


def _as_dict(obj: Any) -> dict:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    raise TypeError(f"unexpected response type: {type(obj).__name__}")


def _parse_action(call: dict) -> ToolAction:
    function = call.get("function") or {}
    name = str(function.get("name") or "")
    raw = function.get("arguments") or "{}"
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
        return ToolAction(name=name, args=args, call_id=str(call.get("id") or ""))
    except (ValueError, TypeError):
        return ToolAction(
            name=name, args={"raw": str(raw)}, call_id=str(call.get("id") or ""), malformed=True
        )


class ChatPolicy:
    def __init__(
        self,
        client: ChatClient,
        model: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 4_096,
    ) -> None:
        self.client = client
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._messages: list[dict] = []
        self._usage = Usage()

    def start(self, system_prompt: str, task_prompt: str) -> None:
        self._messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": task_prompt},
        ]
        self._usage = Usage()

    def usage(self) -> Usage:
        return self._usage

    def step(self, observations: Sequence[Observation]) -> Turn:
        for obs in observations:
            self._messages.append(
                {"role": "tool", "tool_call_id": obs.call_id, "content": obs.content}
            )
        response = _as_dict(
            self.client.chat.completions.create(
                model=self.model_name,
                messages=self._messages,
                tools=TOOL_SCHEMAS,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        )
        usage = response.get("usage") or {}
        self._usage = self._usage + Usage(
            int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        )
        message = (response.get("choices") or [{}])[0].get("message") or {}
        text = _THINK.sub("", message.get("content") or "").strip()
        calls = message.get("tool_calls") or []
        self._messages.append(
            {"role": "assistant", "content": message.get("content"), "tool_calls": calls}
            if calls
            else {"role": "assistant", "content": message.get("content") or ""}
        )
        actions = tuple(_parse_action(_as_dict(c)) for c in calls)
        for action in actions:
            if action.name == FINISH and not action.malformed:
                return Turn(text=text, finish_report=str(action.args.get("report", "")))
        return Turn(text=text, actions=actions)
