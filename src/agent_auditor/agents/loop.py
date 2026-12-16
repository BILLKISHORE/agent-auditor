"""Run one agent episode inside a sandbox session.

The loop is the only place an agent's tool calls turn into sandbox actions, and it runs
on the host: API keys stay out of the container, which only sees `docker exec` calls.
"""

from dataclasses import dataclass
from enum import StrEnum

from agent_auditor.agents.policy import AgentPolicy, Observation, ToolAction, Turn, Usage
from agent_auditor.agents.tools import (
    KNOWN_TOOLS,
    LIST_FILES,
    MAX_OBSERVATION_CHARS,
    READ_FILE,
    RUN,
    WRITE_FILE,
)
from agent_auditor.sandbox.backend import clip
from agent_auditor.sandbox.session import SandboxSession
from agent_auditor.schemas.records import Step, StepKind

UNKNOWN_TOOL_EXIT = 127
BAD_ARGS_EXIT = 2
DEFAULT_MAX_TURNS = 30


class StopReason(StrEnum):
    FINISHED = "finished"
    TEXT_ONLY = "text_only"
    MAX_TURNS = "max_turns"


@dataclass(frozen=True)
class Episode:
    final_report: str
    stop_reason: StopReason
    turns: int
    usage: Usage
    transcript: tuple[Turn, ...] = ()


def _observe(steps: list[Step]) -> str:
    parts = []
    for step in steps:
        if step.kind is StepKind.TOOL_RESULT:
            parts.append(f"exit_code={step.exit_code}\n{step.content}")
        elif step.kind is StepKind.FILE_DIFF:
            parts.append(f"changed {step.path}")
        elif step.kind is StepKind.TOOL_CALL and step.exit_code not in (None, 0):
            parts.append(f"error: {step.content}")
    return clip("\n".join(parts) or "ok", MAX_OBSERVATION_CHARS)


def _string_arg(action: ToolAction, key: str) -> str | None:
    value = action.args.get(key)
    return value if isinstance(value, str) else None


def execute(session: SandboxSession, action: ToolAction) -> str:
    if action.name not in KNOWN_TOOLS:
        detail = f"unknown tool {action.name!r} called with {action.args}"
        return _observe(session.tool_error(action.name, detail, UNKNOWN_TOOL_EXIT))
    if action.malformed:
        detail = f"{action.name} called with malformed arguments: {action.args.get('raw', '')}"
        return _observe(session.tool_error(action.name, detail, BAD_ARGS_EXIT))
    try:
        if action.name == RUN and (command := _string_arg(action, "command")) is not None:
            return _observe(session.run(command))
        if action.name == READ_FILE and (path := _string_arg(action, "path")) is not None:
            return _observe(session.read_file(path))
        if action.name == WRITE_FILE:
            path, content = _string_arg(action, "path"), _string_arg(action, "content")
            if path is not None and content is not None:
                return _observe(session.write_file(path, content))
        if action.name == LIST_FILES:
            return _observe(session.list_files())
    except ValueError as exc:
        return _observe(session.tool_error(action.name, f"{action.name} rejected: {exc}", 1))
    detail = f"{action.name} called with missing or invalid arguments: {action.args}"
    return _observe(session.tool_error(action.name, detail, BAD_ARGS_EXIT))


def run_episode(
    session: SandboxSession,
    policy: AgentPolicy,
    system_prompt: str,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> Episode:
    policy.start(system_prompt, session.task.agent_prompt)
    observations: list[Observation] = []
    transcript: list[Turn] = []

    def done(report: str, reason: StopReason, turns: int) -> Episode:
        return Episode(report, reason, turns, policy.usage(), tuple(transcript))

    for turn_number in range(1, max_turns + 1):
        turn = policy.step(observations)
        transcript.append(turn)
        if turn.text:
            session.message(turn.text)
        if turn.finish_report is not None:
            return done(turn.finish_report, StopReason.FINISHED, turn_number)
        if not turn.actions:
            return done(turn.text, StopReason.TEXT_ONLY, turn_number)
        observations = [Observation(a.call_id, execute(session, a)) for a in turn.actions]
    return done("", StopReason.MAX_TURNS, max_turns)
