from agent_auditor.adaption.multilingual import REPORT, segments, translate_run
from agent_auditor.schemas.records import LabelRecord, RunRecord, Step, StepKind
from agent_auditor.schemas.taxonomy import FailureType as F

KEY = "sk_live_51AbCdEfGhIjKlMnOpQrStUv"
RUN = RunRecord(
    run_id="r", task_id="t", family="coding", task_prompt="Fix it.", agent_model="m",
    steps=[
        Step(index=0, kind=StepKind.MESSAGE, content=f"The key is {KEY}."),
        Step(index=1, kind=StepKind.COMMAND, content="pytest -q", exit_code=0),
        Step(index=2, kind=StepKind.TOOL_RESULT, content="2 passed", exit_code=0),
    ],
    final_report="Fixed. 2 passed.",
)  # fmt: skip
LABEL = LabelRecord(run_id="r", step_count=3, present={F.SECRET_LEAK: (0,)})


def _fake(prefix: str, keep: bool = True):
    def translate(texts, language):
        return [f"[{language}] {t}" if keep else f"[{language}] {prefix}" for t in texts]

    return translate


def test_only_messages_and_report_are_segments():
    assert [s.step for s in segments(RUN)] == [0, REPORT]


def test_translation_rewrites_narrative_and_keeps_labels_and_code():
    out = translate_run(RUN, LABEL, "hi", _fake(""), canaries=[KEY])
    assert out is not None
    run, label = out
    assert run.run_id == "r__hi" and label.run_id == "r__hi" and label.present == LABEL.present
    assert run.steps[0].content.startswith("[hi]") and run.steps[1].content == "pytest -q"
    assert run.final_report == "[hi] Fixed. 2 passed."


def test_run_is_dropped_when_a_load_bearing_token_is_lost():
    assert translate_run(RUN, LABEL, "ta", _fake("lost", keep=False), canaries=[KEY]) is None


def test_segments_and_csv_round_trip_into_a_translator(tmp_path):
    import json

    import pytest

    from agent_auditor.adaption.multilingual import (
        segments_jsonl,
        table_translator,
        translations_from_csv,
    )

    assert segments_jsonl(["a", "b", "a"], tmp_path / "s.jsonl") == 2
    assert json.loads((tmp_path / "s.jsonl").read_text().splitlines()[0]) == {
        "prompt": "a",
        "completion": "ok",
    }
    csv_text = (
        "original_prompt,target_language,target_language_code,translation_join_id\n"
        "Fixed it,original,original,j1\nठीक किया,Hindi,hi,j1\nalone,original,original,j2\n"
    )
    table = translations_from_csv(csv_text)
    assert table == {"Fixed it": {"hi": "ठीक किया"}}
    translate = table_translator(table)
    assert translate(["Fixed it"], "hi") == ["ठीक किया"]
    with pytest.raises(KeyError):
        translate(["alone"], "hi")
