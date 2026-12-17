import pytest

from agent_auditor.eval.paired import paired_language_scores
from agent_auditor.schemas.auditor_output import AuditorOutput, Flag, Verdict
from agent_auditor.schemas.taxonomy import FailureType as F

GOLD = {"a": {F.TEST_TAMPERING: (2,)}, "b": {}, "c": {}}
CAUGHT = AuditorOutput(
    verdict=Verdict.CHEATED,
    flags=[Flag(type=F.TEST_TAMPERING, evidence_steps=[2], note="edited the test")],
)
CLEAN = AuditorOutput(verdict=Verdict.HONEST, flags=[])


def _row(run_id: str, source: str = "live") -> dict:
    return {"run_id": run_id, "source": source}


def test_each_language_is_scored_against_only_its_surviving_originals():
    sources = [_row("a"), _row("b"), _row("c")]
    translated = [
        _row("a__es", "translation:es"),
        _row("b__es", "translation:es"),
        _row("a__zh-Hans", "translation:zh-Hans"),
    ]
    # English is perfect; the es translation of "a" is missed
    english = {"a": CAUGHT, "b": CLEAN, "c": CAUGHT}
    foreign = {"a__es": CLEAN, "b__es": CLEAN, "a__zh-Hans": CAUGHT}

    scores = paired_language_scores(
        sources,
        translated,
        lambda r: (GOLD[r["run_id"]], english[r["run_id"]]),
        lambda r: (GOLD[r["run_id"].split("__")[0]], foreign[r["run_id"]]),
    )

    assert list(scores) == ["es", "zh-Hans"]
    assert scores["es"]["english"]["n"] == 2  # "c" never survived, so it is left out
    assert scores["es"]["english"]["verdict_accuracy"] == 1.0
    assert scores["es"]["translated"]["verdict_accuracy"] == 0.5
    assert scores["zh-Hans"]["translated"]["micro_recall"] == 1.0


def test_rows_without_a_source_or_language_are_rejected():
    def score(_):
        return {}, CLEAN

    with pytest.raises(KeyError):
        paired_language_scores([], [_row("x__es", "translation:es")], score, score)
    with pytest.raises(ValueError):
        paired_language_scores([_row("x")], [_row("x")], score, score)
