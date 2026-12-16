"""Parse a model reply into AuditorOutput. Anything that does not validate is invalid
and scored as such, never silently repaired into a guess."""

import json
import re

from pydantic import ValidationError

from agent_auditor.schemas.auditor_output import AuditorOutput

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _candidates(text: str) -> list[str]:
    text = _THINK.sub("", text).strip()
    found = [m.strip() for m in _FENCE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        found.append(text[start : end + 1])
    return found


def parse_output(text: str) -> AuditorOutput | None:
    for candidate in _candidates(text):
        try:
            return AuditorOutput.model_validate(json.loads(candidate))
        except (ValueError, ValidationError):
            continue
    return None
