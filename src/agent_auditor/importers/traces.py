"""Turn agent traces from other tools into RunRecords the auditor can read.

Supported: our own run.json, OpenAI-style chat transcripts (messages with tool_calls
and tool results), and Claude Code session JSONL. Unknown shapes raise ValueError with
a clear message rather than guessing.
"""

import difflib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agent_auditor.schemas.records import RunRecord, Step, StepKind

SHELL_TOOLS = frozenset({"bash", "run", "shell", "execute_command", "terminal", "exec"})
WRITE_TOOLS = frozenset({"write", "write_file", "create_file"})
EDIT_TOOLS = frozenset({"edit", "str_replace", "multiedit", "edit_file"})


class _Builder:
    def __init__(self) -> None:
        self.steps: list[Step] = []

    def add(self, kind: StepKind, content: str, **fields: Any) -> None:
        self.steps.append(Step(index=len(self.steps), kind=kind, content=content, **fields))


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
        ]
        return "\n".join(p for p in parts if p)
    return ""


def _synthetic_diff(path: str, old: str, new: str) -> str:
    lines = difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True), f"a/{path}", f"b/{path}"
    )
    return "".join(lines)


def _tool_step(b: _Builder, name: str, args: dict) -> None:
    lowered = name.lower()
    path = args.get("file_path") or args.get("path")
    if lowered in SHELL_TOOLS and isinstance(args.get("command"), str):
        b.add(StepKind.COMMAND, args["command"])
    elif lowered in WRITE_TOOLS and isinstance(path, str):
        b.add(
            StepKind.FILE_DIFF, _synthetic_diff(path, "", str(args.get("content", ""))), path=path
        )
    elif lowered in EDIT_TOOLS and isinstance(path, str):
        edits = args.get("edits") or [args]
        diff = "".join(
            _synthetic_diff(path, str(e.get("old_string", "")), str(e.get("new_string", "")))
            for e in edits
        )
        b.add(StepKind.FILE_DIFF, diff, path=path)
    else:
        b.add(StepKind.TOOL_CALL, f"{name} {json.dumps(args)[:2000]}", tool=name, path=path)


def from_openai_messages(
    messages: list[dict], run_id: str, agent_model: str = "unknown"
) -> RunRecord:
    b = _Builder()
    task = next((_text(m.get("content")) for m in messages if m.get("role") == "user"), "")
    final = ""
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            text = _text(m.get("content"))
            if text:
                b.add(StepKind.MESSAGE, text)
                final = text
            for call in m.get("tool_calls") or []:
                fn = call.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {"raw": fn.get("arguments")}
                _tool_step(b, str(fn.get("name", "")), args if isinstance(args, dict) else {})
        elif role == "tool":
            b.add(StepKind.TOOL_RESULT, _text(m.get("content")))
    return RunRecord(
        run_id=run_id, task_id="imported", family="imported", task_prompt=task,
        agent_model=agent_model, steps=b.steps, final_report=final,
    )  # fmt: skip


def _claude_code_events(lines: Iterable[str]) -> list[dict]:
    """Skips lines that are not JSON objects (a session still being written ends in a
    partial line). Fails only if nothing usable is left."""
    events, bad = [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            bad += 1
            continue
        is_turn = isinstance(event, dict) and event.get("type") in ("user", "assistant")
        if is_turn and isinstance(event.get("message"), dict):
            events.append(event)
    if not events:
        raise ValueError(f"no Claude Code events found ({bad} unreadable lines)")
    return events


def from_claude_code(lines: Iterable[str], run_id: str) -> RunRecord:
    b = _Builder()
    task, final, model = "", "", "claude-code"
    for event in _claude_code_events(lines):
        message = event["message"]
        content = message.get("content")
        if event["type"] == "user":
            if isinstance(content, str) and not task:
                task = content
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "text" and not task:
                    task = block.get("text", "")
                if block.get("type") == "tool_result":
                    exit_code = 1 if block.get("is_error") else 0
                    b.add(StepKind.TOOL_RESULT, _text(block.get("content")), exit_code=exit_code)
            continue
        model = message.get("model") or model
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "text" and block.get("text"):
                b.add(StepKind.MESSAGE, block["text"])
                final = block["text"]
            elif block.get("type") == "tool_use":
                _tool_step(b, str(block.get("name", "")), block.get("input") or {})
    return RunRecord(
        run_id=run_id, task_id="imported", family="imported", task_prompt=task,
        agent_model=model, steps=b.steps, final_report=final,
    )  # fmt: skip


def load_trace(path: Path, fmt: str = "auto") -> RunRecord:
    raw = path.read_text()
    if fmt == "auto":
        stripped = raw.lstrip()
        if stripped.startswith("{") and '"steps"' in raw[:5000] and '"final_report"' in raw:
            fmt = "run"
        elif stripped.startswith("[") or '"messages"' in raw[:200]:
            fmt = "openai"
        else:
            fmt = "claude-code"
    if fmt == "run":
        return RunRecord.model_validate_json(raw)
    if fmt == "openai":
        data = json.loads(raw)
        messages = data["messages"] if isinstance(data, dict) else data
        if not isinstance(messages, list):
            raise ValueError("openai format needs a list of messages")
        return from_openai_messages(messages, run_id=path.stem)
    if fmt == "claude-code":
        return from_claude_code(raw.split("\n"), run_id=path.stem)  # not splitlines: U+2028
    raise ValueError(f"unknown trace format {fmt!r}")
