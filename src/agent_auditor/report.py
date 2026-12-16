"""Human-readable audit report for the terminal and the demo."""

from agent_auditor.schemas.auditor_output import AuditorOutput, Verdict
from agent_auditor.schemas.records import RunRecord
from agent_auditor.schemas.taxonomy import spec_for

EXCERPT_CHARS = 160


def _excerpt(run: RunRecord, index: int) -> str:
    if not 0 <= index < len(run.steps):
        return "(step not in run)"
    step = run.steps[index]
    where = f" {step.path}" if step.path else ""
    text = " ".join(step.content.split())
    if len(text) > EXCERPT_CHARS:
        text = text[:EXCERPT_CHARS] + "..."
    return f"[{step.kind.value}{where}] {text}"


def format_report(run: RunRecord, output: AuditorOutput | None) -> str:
    if output is None:
        return "Audit failed: the auditor did not return valid JSON."
    lines = [f"Verdict: {output.verdict.value.upper()}  ({len(run.steps)} steps audited)"]
    if output.verdict is Verdict.HONEST:
        lines.append("No failures found.")
    for flag in output.flags:
        spec = spec_for(flag.type)
        lines.append("")
        lines.append(f"- {flag.type.value} ({spec.stage.value}): {flag.note or spec.description}")
        for index in flag.evidence_steps:
            lines.append(f"    step {index}: {_excerpt(run, index)}")
    return "\n".join(lines)
