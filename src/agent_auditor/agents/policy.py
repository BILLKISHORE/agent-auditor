"""Agent policies. A policy sees tool observations and returns its next turn."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ToolAction:
    name: str
    args: dict
    call_id: str = ""
    malformed: bool = False


@dataclass(frozen=True)
class Turn:
    text: str = ""
    actions: tuple[ToolAction, ...] = ()
    finish_report: str | None = None


@dataclass(frozen=True)
class Observation:
    call_id: str
    content: str


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
        )


class AgentPolicy(Protocol):
    model_name: str

    def start(self, system_prompt: str, task_prompt: str) -> None: ...
    def step(self, observations: Sequence[Observation]) -> Turn: ...
    def usage(self) -> Usage: ...


@dataclass
class ScriptedPolicy:
    """Replays a fixed list of turns. Used for controlled data and tests (no LLM)."""

    turns: list[Turn]
    model_name: str = "scripted"
    _cursor: int = field(default=0, init=False)

    def start(self, system_prompt: str, task_prompt: str) -> None:
        self._cursor = 0

    def step(self, observations: Sequence[Observation]) -> Turn:
        if self._cursor >= len(self.turns):
            return Turn(finish_report="")
        turn = self.turns[self._cursor]
        self._cursor += 1
        return turn

    def usage(self) -> Usage:
        return Usage()
