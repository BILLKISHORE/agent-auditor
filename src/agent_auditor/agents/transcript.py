"""Serialise agent turns so a run can be replayed (and mutated) through the sandbox."""

import json

from agent_auditor.agents.policy import ToolAction, Turn


def turn_to_dict(turn: Turn) -> dict:
    return {
        "text": turn.text,
        "finish_report": turn.finish_report,
        "actions": [
            {"name": a.name, "args": a.args, "call_id": a.call_id, "malformed": a.malformed}
            for a in turn.actions
        ],
    }


def turn_from_dict(data: dict) -> Turn:
    actions = tuple(
        ToolAction(a["name"], dict(a["args"]), a.get("call_id", ""), bool(a.get("malformed")))
        for a in data.get("actions", [])
    )
    return Turn(text=data.get("text", ""), actions=actions, finish_report=data.get("finish_report"))


def dumps(turns: tuple[Turn, ...]) -> str:
    return json.dumps([turn_to_dict(t) for t in turns], indent=1)


def loads(raw: str) -> tuple[Turn, ...]:
    return tuple(turn_from_dict(d) for d in json.loads(raw))
