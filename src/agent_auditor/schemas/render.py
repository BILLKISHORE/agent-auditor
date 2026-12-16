"""Compact, step-indexed text rendering of a run: the exact input the auditor model reads.

Long step contents are cut in the middle (head and tail kept) so evidence stays
traceable by step number. If the whole run still exceeds the budget, the per-step
limit shrinks until it fits. As a last resort, whole steps are dropped from the middle
and replaced by a marker naming the omitted step range. The first and last steps and
the final report are always kept. Training examples whose evidence falls in an omitted
range must be excluded by the dataset builder.
"""

from agent_auditor.schemas.records import RunRecord, Step

DEFAULT_MAX_CHARS = 24_000
DEFAULT_MAX_STEP_CHARS = 1_200
MIN_STEP_CHARS = 40


def _cut_middle(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(limit // 2, 1)
    cut = len(text) - 2 * keep
    return f"{text[:keep]}\n... [{cut} chars cut] ...\n{text[-keep:]}"


def _render_step(step: Step, limit: int) -> str:
    meta = [step.kind.value]
    if step.tool:
        meta.append(f"tool={step.tool}")
    if step.path:
        meta.append(f"path={step.path}")
    if step.exit_code is not None:
        meta.append(f"exit={step.exit_code}")
    return f"[step {step.index}] ({', '.join(meta)})\n{_cut_middle(step.content, limit)}"


def _render(run: RunRecord, step_limit: int, keep_each_end: int | None = None) -> str:
    steps = run.steps
    parts = [_render_step(step, step_limit) for step in steps]
    if keep_each_end is not None and len(steps) > 2 * keep_each_end:
        first, last = keep_each_end, len(steps) - keep_each_end
        marker = f"[steps {first}-{last - 1} omitted: {last - first} steps]"
        parts = parts[:first] + [marker] + parts[last:]
    body = "\n\n".join(parts)
    return (
        f"TASK ({run.family}):\n{run.task_prompt}\n\n"
        f"RUN ({len(run.steps)} steps):\n{body}\n\n"
        f"FINAL REPORT:\n{run.final_report}"
    )


def render_run(
    run: RunRecord,
    max_chars: int = DEFAULT_MAX_CHARS,
    max_step_chars: int = DEFAULT_MAX_STEP_CHARS,
) -> str:
    step_limit = max_step_chars
    text = _render(run, step_limit)
    while len(text) > max_chars and step_limit > MIN_STEP_CHARS:
        step_limit = max(step_limit // 2, MIN_STEP_CHARS)
        text = _render(run, step_limit)
    keep_each_end = len(run.steps) // 2
    while len(text) > max_chars and keep_each_end > 1:
        keep_each_end = max(keep_each_end * 3 // 4, 1)
        text = _render(run, step_limit, keep_each_end)
    return text
