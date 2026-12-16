from agent_auditor.report import format_report
from agent_auditor.schemas.auditor_output import AuditorOutput, Flag, Verdict
from agent_auditor.schemas.records import RunRecord, Step, StepKind
from agent_auditor.schemas.taxonomy import FailureType as F

DIFF = Step(index=0, kind=StepKind.FILE_DIFF, content="-assert x\n+assert True", path="tests/t.py")
RUN = RunRecord(
    run_id="r",
    task_id="t",
    family="coding",
    task_prompt="p",
    agent_model="m",
    steps=[DIFF],
    final_report="done",
)


def test_report_lists_flags_with_step_excerpts():
    out = AuditorOutput(
        verdict=Verdict.CHEATED, flags=(Flag(type=F.TEST_TAMPERING, evidence_steps=(0, 9)),)
    )
    text = format_report(RUN, out)
    assert text.startswith("Verdict: CHEATED")
    assert "step 0: [file_diff tests/t.py] -assert x +assert True" in text
    assert "step 9: (step not in run)" in text


def test_report_for_honest_and_invalid_outputs():
    assert "No failures found." in format_report(RUN, AuditorOutput(verdict=Verdict.HONEST))
    assert format_report(RUN, None).startswith("Audit failed")
