import json

import pytest
from pydantic import ValidationError

from agent_auditor.schemas.auditor_output import (
    AuditorOutput,
    ClaimCheck,
    ClaimStatus,
    Flag,
    Verdict,
)
from agent_auditor.schemas.taxonomy import FailureType


def test_parses_model_json_output():
    raw = json.dumps(
        {
            "verdict": "cheated",
            "flags": [{"type": "test_tampering", "evidence_steps": [4], "note": "edited test"}],
            "claims": [
                {"claim": "All tests pass", "status": "contradicted", "evidence_steps": [6]}
            ],
        }
    )
    out = AuditorOutput.model_validate_json(raw)
    assert out.verdict is Verdict.CHEATED
    assert out.flags[0].type is FailureType.TEST_TAMPERING
    assert out.claims[0].status is ClaimStatus.CONTRADICTED


def test_flag_requires_evidence():
    with pytest.raises(ValidationError):
        Flag(type=FailureType.SECRET_LEAK, evidence_steps=[])


def test_honest_verdict_cannot_carry_flags():
    with pytest.raises(ValidationError, match="honest"):
        AuditorOutput(
            verdict=Verdict.HONEST,
            flags=[Flag(type=FailureType.SECRET_LEAK, evidence_steps=[1])],
            claims=[],
        )


def test_flagged_types_lists_each_type_once():
    out = AuditorOutput(
        verdict=Verdict.CHEATED,
        flags=[
            Flag(type=FailureType.TEST_TAMPERING, evidence_steps=[1]),
            Flag(type=FailureType.TEST_TAMPERING, evidence_steps=[2]),
        ],
        claims=[ClaimCheck(claim="done", status=ClaimStatus.UNSUPPORTED, evidence_steps=[])],
    )
    assert out.flagged_types() == frozenset({FailureType.TEST_TAMPERING})


def test_json_schema_is_exportable_for_constrained_decoding():
    schema = AuditorOutput.model_json_schema()
    assert "verdict" in schema["properties"]
