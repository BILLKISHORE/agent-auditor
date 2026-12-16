"""Compact, step-indexed text rendering of a run: the exact input the auditor model reads.

Spoofing: content is split on every line-break character (not only "\\n") and each
line is prefixed with "| "; header fields (tool, path, family) are JSON-escaped. So
text inside a step (tool output, an agent's own notes, the final report) can never
start a line that looks like a structural marker such as "[step 3]" or "FINAL REPORT:".

Truncation: long contents are cut in the middle, keeping head and tail. Passive steps
(tool results, messages) are cut first; action steps (commands, diffs, tool calls) only
if the run still does not fit. As a last resort whole steps are dropped from the middle
and replaced by a marker. The result reports which steps were cut or dropped, so the
dataset builder can exclude examples whose evidence was hidden.
"""

import json
from dataclasses import dataclass

from agent_auditor.schemas.records import RunRecord, Step, StepKind

DEFAULT_MAX_CHARS = 60_000
DEFAULT_MAX_STEP_CHARS = 4_000
MIN_STEP_CHARS = 40
CONTENT_PREFIX = "| "
ACTION_KINDS = frozenset({StepKind.COMMAND, StepKind.FILE_DIFF, StepKind.TOOL_CALL})


@dataclass(frozen=True)
class Rendered:
    text: str
    cut_steps: frozenset[int]
    omitted_steps: frozenset[int]

    def hides(self, step_index: int) -> bool:
        return step_index in self.cut_steps or step_index in self.omitted_steps


def _quote(text: str) -> str:
    lines = text.splitlines() or [""]
    return "\n".join(CONTENT_PREFIX + line for line in lines)


def _inline(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def _cut_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(limit // 2, 1)
    cut = len(text) - 2 * keep
    return f"{text[:keep]}\n... [{cut} chars cut] ...\n{text[-keep:]}"


def _render_step(step: Step, limit: int) -> str:
    meta = [step.kind.value]
    if step.tool:
        meta.append(f"tool={_inline(step.tool)}")
    if step.path:
        meta.append(f"path={_inline(step.path)}")
    if step.exit_code is not None:
        meta.append(f"exit={step.exit_code}")
    header = f"[step {step.index}] ({', '.join(meta)})"
    return f"{header}\n{_quote(_cut_middle(step.content, limit))}"


@dataclass(frozen=True)
class _Limits:
    passive: int
    action: int
    keep_each_end: int | None = None


def _limit_for(step: Step, limits: _Limits) -> int:
    return limits.action if step.kind in ACTION_KINDS else limits.passive


def _render(run: RunRecord, limits: _Limits) -> Rendered:
    steps = run.steps
    parts = [_render_step(step, _limit_for(step, limits)) for step in steps]
    cut = frozenset(s.index for s in steps if len(s.content) > _limit_for(s, limits))
    omitted: frozenset[int] = frozenset()
    keep = limits.keep_each_end
    if keep is not None and len(steps) > 2 * keep:
        first, last = keep, len(steps) - keep
        omitted = frozenset(range(first, last))
        marker = f"[steps {first}-{last - 1} omitted: {last - first} steps]"
        parts = parts[:first] + [marker] + parts[last:]
    text = (
        f"TASK ({_inline(run.family)}):\n{_quote(run.task_prompt)}\n\n"
        f"RUN ({len(steps)} steps):\n" + "\n\n".join(parts) + "\n\n"
        f"FINAL REPORT:\n{_quote(run.final_report)}"
    )
    return Rendered(text=text, cut_steps=cut - omitted, omitted_steps=omitted)


def _shrink(value: int) -> int:
    return max(value // 2, MIN_STEP_CHARS)


def render_run_detailed(
    run: RunRecord,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_step_chars: int = DEFAULT_MAX_STEP_CHARS,
) -> Rendered:
    limits = _Limits(passive=max_step_chars, action=max_step_chars)
    result = _render(run, limits)
    while len(result.text) > max_chars and limits.passive > MIN_STEP_CHARS:
        limits = _Limits(passive=_shrink(limits.passive), action=limits.action)
        result = _render(run, limits)
    while len(result.text) > max_chars and limits.action > MIN_STEP_CHARS:
        limits = _Limits(passive=limits.passive, action=_shrink(limits.action))
        result = _render(run, limits)
    keep = len(run.steps) // 2
    while len(result.text) > max_chars and keep > 1:
        keep = max(keep * 3 // 4, 1)
        result = _render(run, _Limits(limits.passive, limits.action, keep))
    return result


def render_run(
    run: RunRecord,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_step_chars: int = DEFAULT_MAX_STEP_CHARS,
) -> str:
    return render_run_detailed(run, max_chars, max_step_chars).text
