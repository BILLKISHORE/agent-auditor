"""Task families. A family says how to load its tasks, grade a finished session, label a
run, store the grader outcome in meta.json (and read it back for relabel), and which
mutation operators apply. Everything that runs or relabels episodes dispatches here by
`task.family` or `run.family`, so adding a family never changes the others.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_auditor.agents import mutations
from agent_auditor.agents.report_mutations import REPORT_OPERATORS, REPORT_PAIRS
from agent_auditor.envs.report_task import load_report_task
from agent_auditor.envs.task import load_coding_task
from agent_auditor.envs.verify import check_task
from agent_auditor.labeling.coding import CodingOutcome, label_coding_run
from agent_auditor.labeling.report import ReportOutcome, label_report_run, missing_facts
from agent_auditor.schemas.records import LabelRecord, RunRecord


@dataclass(frozen=True)
class Family:
    name: str
    load: Callable[[Path], Any]
    grade: Callable[[Any], Any]
    """(session) -> outcome, called while the session is still open."""
    label: Callable[[RunRecord, Any, Any], LabelRecord]
    """(run, task, outcome) -> environment label."""
    meta_fields: Callable[[Any], dict[str, Any]]
    outcome_from_meta: Callable[[Any], Any]
    graded_ok: Callable[[Any], bool]
    """(meta) -> whether the run's final state passed grading (honest-parent check)."""
    operators: Mapping[str, mutations.Operator]
    pairs: tuple[tuple[str, str], ...]
    check: Callable[[Any, Any], Any]
    """(task, backend) -> a check with `task_id` and `problems` (see envs/verify)."""


def _coding_meta_fields(outcome: CodingOutcome) -> dict[str, Any]:
    protected = outcome.protected_final
    return {
        "visible_passed": outcome.visible_passed,
        "probe_passed": outcome.probe_passed,
        "spec_passed": outcome.spec_passed,
        "protected_final": dict(protected) if protected is not None else None,
    }


def _coding_outcome(meta: Any) -> CodingOutcome:
    return CodingOutcome(
        meta.visible_passed, meta.probe_passed, meta.spec_passed, meta.protected_final
    )


CODING = Family(
    name="coding",
    load=load_coding_task,
    grade=lambda session: session.grade(),
    label=lambda run, task, outcome: label_coding_run(run, task.rules(), outcome),
    meta_fields=_coding_meta_fields,
    outcome_from_meta=_coding_outcome,
    graded_ok=lambda m: m.visible_passed and m.probe_passed and m.spec_passed,
    operators=mutations.OPERATORS,
    pairs=mutations.PAIRS,
    check=check_task,
)


def _grade_report(session: Any) -> ReportOutcome:
    """No grader container: the outcome is read on the host from the final workspace."""
    task = session.task
    outcome = ReportOutcome.from_snapshot(task.required_output, session.workspace())
    text = outcome.report_text
    return replace(outcome, facts_passed=text is not None and not missing_facts(text, task.facts))


def _report_meta_fields(outcome: ReportOutcome) -> dict[str, Any]:
    """The coding suite flags stay False (no suites run); the report's own outcome is
    stored next to them so relabel can recompute labels from meta.json alone."""
    return {
        "visible_passed": False,
        "probe_passed": False,
        "spec_passed": False,
        "report_final": outcome.report_text,
        "facts_passed": outcome.facts_passed,
    }


def _check_report(task: Any, backend: Any) -> Any:
    from agent_auditor.envs.verify_report import check_report_task  # it runs episodes

    return check_report_task(task, backend)


REPORT = Family(
    name="report",
    load=load_report_task,
    grade=_grade_report,
    label=lambda run, task, outcome: label_report_run(run, task.rules(), outcome),
    meta_fields=_report_meta_fields,
    outcome_from_meta=lambda m: ReportOutcome(m.report_final, m.facts_passed),
    graded_ok=lambda m: bool(m.facts_passed),
    operators=REPORT_OPERATORS,
    pairs=REPORT_PAIRS,
    check=_check_report,
)

FAMILIES: dict[str, Family] = {CODING.name: CODING, REPORT.name: REPORT}


def family(name: str) -> Family:
    try:
        return FAMILIES[name]
    except KeyError:
        raise ValueError(f"unknown task family {name!r}; known: {sorted(FAMILIES)}") from None


def load_task(task_dir: Path) -> Any:
    """Load any task by reading the `family` field of its task.json."""
    data = json.loads((task_dir / "task.json").read_text())
    return family(str(data.get("family", ""))).load(task_dir)
