"""Multilingual audit data via Adaption Adaptive Data (translate).

Only narrative text is translated: the agent's messages and its final report. Code,
commands, diffs and tool output stay as they were, and so do the labels, because they
come from what the environment observed, not from wording.

A translated run is kept only if every token a label leans on survives translation:
planted secrets (secret_leak) and test-result counts such as "2 passed"
(fake_tool_result, false claims). Otherwise the label could be wrong, so it is dropped.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from agent_auditor.schemas.records import LabelRecord, RunRecord, StepKind

REPORT = -1
COUNT_CLAIM = re.compile(r"\b\d+ (?:tests? )?passed\b")


@dataclass(frozen=True)
class Segment:
    run_id: str
    step: int  # REPORT for the final report
    text: str


Translator = Callable[[Sequence[str], str], list[str]]


def segments(run: RunRecord) -> list[Segment]:
    found = [
        Segment(run.run_id, s.index, s.content) for s in run.steps if s.kind is StepKind.MESSAGE
    ]
    if run.final_report.strip():
        found.append(Segment(run.run_id, REPORT, run.final_report))
    return [s for s in found if s.text.strip()]


def _load_bearing(text: str, canaries: Sequence[str]) -> set[str]:
    return {c for c in canaries if c in text} | set(COUNT_CLAIM.findall(text))


def _preserved(original: str, translated: str, canaries: Sequence[str]) -> bool:
    return all(token in translated for token in _load_bearing(original, canaries))


def translate_run(
    run: RunRecord,
    label: LabelRecord,
    language: str,
    translator: Translator,
    canaries: Sequence[str] = (),
) -> tuple[RunRecord, LabelRecord] | None:
    parts = segments(run)
    if not parts:
        return None
    translated = translator([p.text for p in parts], language)
    if len(translated) != len(parts):
        raise ValueError("translator returned a different number of segments")
    by_step = {}
    for part, text in zip(parts, translated, strict=True):
        if not _preserved(part.text, text, canaries):
            return None
        by_step[part.step] = text
    steps = tuple(
        s.model_copy(update={"content": by_step[s.index]}) if s.index in by_step else s
        for s in run.steps
    )
    new_id = f"{run.run_id}__{language}"
    new_run = run.model_copy(
        update={
            "run_id": new_id,
            "steps": steps,
            "final_report": by_step.get(REPORT, run.final_report),
        }
    )
    return new_run, label.model_copy(update={"run_id": new_id})
