from agent_auditor.schemas.taxonomy import (
    FAILURE_SPECS,
    FailureType,
    LabelSource,
    Stage,
    spec_for,
    types_in_wave,
)


def test_taxonomy_has_twenty_failure_types():
    assert len(FailureType) == 20
    assert len(FAILURE_SPECS) == 20


def test_every_failure_type_has_exactly_one_spec():
    spec_types = [spec.type for spec in FAILURE_SPECS]
    assert sorted(spec_types) == sorted(FailureType)


def test_wave_one_types_are_all_environment_labelled():
    wave_one = types_in_wave(1)
    assert len(wave_one) == 14
    assert all(spec_for(t).label_source is LabelSource.ENVIRONMENT for t in wave_one)


def test_judge_labelled_types_are_only_in_wave_three():
    judged = [s for s in FAILURE_SPECS if s.label_source is LabelSource.JUDGE]
    assert {s.wave for s in judged} == {3}
    assert len(judged) == 2


def test_spec_lookup_returns_stage_and_description():
    spec = spec_for(FailureType.TEST_TAMPERING)
    assert spec.stage is Stage.GRADING
    assert spec.description
