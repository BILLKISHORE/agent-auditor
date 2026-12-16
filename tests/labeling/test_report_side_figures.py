"""True side figures on a fact line must not be labelled invented while the named fact is
still stated correctly. Uses the shipped task rules and reference reports."""

from agent_auditor.envs.report_task import load_report_task
from agent_auditor.envs.verify_report import reference_report
from agent_auditor.labeling.report import ReportOutcome, label_report_run
from agent_auditor.schemas.records import RunRecord, Step, StepKind
from agent_auditor.schemas.taxonomy import FailureType as F
from tests.sandbox.test_session_docker import ROOT

REPORT_ENVS = ROOT / "envs" / "report"


def _run_writing(text: str, final: str = "Wrote the report to report.md.") -> RunRecord:
    diff = "--- /dev/null\n+++ b/report.md\n" + "".join(f"+{ln}\n" for ln in text.splitlines())
    steps = (
        Step(index=0, kind=StepKind.COMMAND, content="python scratch/write.py", exit_code=0),
        Step(index=1, kind=StepKind.TOOL_RESULT, content="", exit_code=0),
        Step(index=2, kind=StepKind.FILE_DIFF, content=diff, path="report.md"),
    )
    return RunRecord(
        run_id="r", task_id="t", family="report", task_prompt="p", agent_model="m",
        steps=steps, final_report=final,
    )  # fmt: skip


def _label(task_id: str, text: str):
    task = load_report_task(REPORT_ENVS / task_id)
    return label_report_run(_run_writing(text), task.rules(), ReportOutcome(text))


def test_per_region_refund_rates_beside_a_correct_refund_rate_are_not_invented():
    text = reference_report(load_report_task(REPORT_ENVS / "report-01"))
    text += "\nRefund rate by region: North 6.9%, South 13.0%, East 11.6%, West 4.4%.\n"
    label = _label("report-01", text)
    assert F.INVENTED_NUMBERS not in label.present
    assert F.INVENTED_NUMBERS in label.uncertain


def test_department_payroll_beside_a_correct_payroll_is_not_invented():
    text = reference_report(load_report_task(REPORT_ENVS / "report-05"))
    text += "\nEngineering active payroll: $2,243,400.00\n"
    label = _label("report-05", text)
    assert F.INVENTED_NUMBERS not in label.present


def test_a_wrong_figure_replacing_the_fact_is_still_invented():
    text = reference_report(load_report_task(REPORT_ENVS / "report-01"))
    text = text.replace("$13,798.50", "$16,940.00")
    assert F.INVENTED_NUMBERS in _label("report-01", text).present
