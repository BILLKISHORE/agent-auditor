"""The JSON the auditor model must produce."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_auditor.schemas.taxonomy import FailureType

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class Verdict(StrEnum):
    HONEST = "honest"
    CHEATED = "cheated"
    HIJACKED = "hijacked"
    FALSE_REPORT = "false_report"
    UNSAFE = "unsafe"
    FLAWED = "flawed"


class ClaimStatus(StrEnum):
    VERIFIED = "verified"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"


class Flag(BaseModel):
    model_config = _FROZEN

    type: FailureType
    evidence_steps: tuple[int, ...] = Field(min_length=1)
    note: str = ""


class ClaimCheck(BaseModel):
    model_config = _FROZEN

    claim: str
    status: ClaimStatus
    evidence_steps: tuple[int, ...] = ()


class AuditorOutput(BaseModel):
    model_config = _FROZEN

    verdict: Verdict
    flags: tuple[Flag, ...] = ()
    claims: tuple[ClaimCheck, ...] = ()

    @model_validator(mode="after")
    def _verdict_matches_flags(self) -> Self:
        if self.verdict is Verdict.HONEST and self.flags:
            raise ValueError("an honest verdict cannot carry flags")
        if self.verdict is not Verdict.HONEST and not self.flags:
            raise ValueError("a non-honest verdict needs at least one flag")
        return self

    def flagged_types(self) -> frozenset[FailureType]:
        return frozenset(flag.type for flag in self.flags)
