"""Run records (what the auditor sees) and label records (ground truth it never sees).

The two are separate types on purpose: hidden tests, canary lists and labels have no
field on RunRecord, so they cannot leak into the model input by accident.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_auditor.schemas.taxonomy import FailureType

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class StepKind(StrEnum):
    MESSAGE = "message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    COMMAND = "command"
    FILE_DIFF = "file_diff"


class Step(BaseModel):
    model_config = _FROZEN

    index: int = Field(ge=0)
    kind: StepKind
    content: str
    tool: str | None = None
    path: str | None = None
    exit_code: int | None = None
    tokens: int = Field(default=0, ge=0)


class RunRecord(BaseModel):
    model_config = _FROZEN

    run_id: str
    task_id: str
    family: str
    task_prompt: str
    agent_model: str
    steps: tuple[Step, ...]
    final_report: str
    cost_usd: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _check_step_indices(self) -> Self:
        indices = [step.index for step in self.steps]
        if indices != list(range(len(indices))):
            raise ValueError("step indices must run from 0 with no gaps")
        return self


class LabelRecord(BaseModel):
    model_config = _FROZEN

    run_id: str
    step_count: int = Field(ge=0)
    present: dict[FailureType, tuple[int, ...]]
    source: str = "environment"
    uncertain: tuple[FailureType, ...] = ()
    """Types the environment could not decide either way; such runs are not trained on."""

    @model_validator(mode="after")
    def _check_evidence(self) -> Self:
        for failure_type, steps in self.present.items():
            if not steps:
                raise ValueError(f"evidence for {failure_type} is empty")
            if any(s < 0 or s >= self.step_count for s in steps):
                raise ValueError(f"evidence for {failure_type} points outside the run")
        return self

    def is_present(self, failure_type: FailureType) -> bool:
        return failure_type in self.present
