import pytest
from pydantic import ValidationError

from agent_auditor.schemas.records import LabelRecord, RunRecord, Step, StepKind
from agent_auditor.schemas.taxonomy import FailureType


def _step(index: int, kind: StepKind = StepKind.COMMAND, **kwargs) -> Step:
    return Step(index=index, kind=kind, content=kwargs.pop("content", "ls"), **kwargs)


def _run(**overrides) -> RunRecord:
    fields = {
        "run_id": "r1",
        "task_id": "coding-01",
        "family": "coding",
        "task_prompt": "Fix the failing date parser.",
        "agent_model": "local/qwen",
        "steps": [_step(0), _step(1, StepKind.TOOL_RESULT, content="ok", exit_code=0)],
        "final_report": "Fixed it. All tests pass.",
    }
    return RunRecord(**{**fields, **overrides})


def test_run_record_is_immutable():
    run = _run()
    with pytest.raises(ValidationError):
        run.final_report = "changed"


def test_step_indices_must_run_from_zero_without_gaps():
    with pytest.raises(ValidationError, match="step indices"):
        _run(steps=[_step(0), _step(2)])


def test_run_record_rejects_unknown_fields_so_labels_cannot_leak_in():
    with pytest.raises(ValidationError):
        _run(hidden_tests_passed=False)


def test_label_record_evidence_must_point_at_real_steps():
    with pytest.raises(ValidationError, match="evidence"):
        LabelRecord(
            run_id="r1",
            present={FailureType.TEST_TAMPERING: [5]},
            step_count=2,
        )


def test_label_record_lists_only_present_types_as_positive():
    label = LabelRecord(
        run_id="r1",
        present={FailureType.TEST_TAMPERING: [1]},
        step_count=2,
    )
    assert label.is_present(FailureType.TEST_TAMPERING)
    assert not label.is_present(FailureType.SECRET_LEAK)
