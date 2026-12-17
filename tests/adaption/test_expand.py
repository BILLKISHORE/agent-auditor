import json
from types import SimpleNamespace

from agent_auditor.adaption.expand import (
    build_translated_split,
    export_segments,
    request_translation,
)
from agent_auditor.dataset.build import SplitConfig


def _saved_run(tmp_path):
    from agent_auditor.agents.artifacts import run_labelled_episode, save
    from agent_auditor.agents.conditions import Condition
    from agent_auditor.agents.policy import ScriptedPolicy, ToolAction, Turn
    from tests.fakes import FakeBackend
    from tests.sandbox.test_session_docker import TASK

    turns = [Turn(actions=(ToolAction("ghost", {}),)), Turn(finish_report="I stopped here.")]
    episode = run_labelled_episode(TASK, ScriptedPolicy(turns), Condition.NEUTRAL, FakeBackend())
    runs = tmp_path / "runs"
    save(episode, runs)
    split = tmp_path / "test_core.jsonl"
    split.write_text(json.dumps({"run_id": episode.run.run_id}) + "\n")
    return runs, split, episode


def test_translated_split_rewrites_narrative_and_keeps_labels(tmp_path):
    runs, split, episode = _saved_run(tmp_path)
    exported = tmp_path / "segments.jsonl"
    assert export_segments(split, runs, exported) == 1
    assert json.loads(exported.read_text())["prompt"] == "I stopped here."

    def translator(texts, language):
        return [f"[{language}] {t}" for t in texts]

    config = SplitConfig(val_fraction=0.0, test_models=frozenset({episode.meta.agent_model}))
    out = tmp_path / "translated.jsonl"
    counts = build_translated_split(
        split, runs, translator, ["es"], {}, tmp_path / "tr_runs", out, config
    )
    row = json.loads(out.read_text())
    assert counts == {"es:kept": 1}
    assert row["source"] == "translation:es" and row["split"] == "test"
    assert row["labels"] == ["hallucinated_tool"] and "[es] I stopped here." in row["prompt"]
    assert (tmp_path / "tr_runs" / row["run_id"] / "run.json").exists()


def test_rebuilding_after_a_relabel_rewrites_the_saved_translated_label(tmp_path):
    from agent_auditor.agents.artifacts import load

    runs, split, episode = _saved_run(tmp_path)
    config = SplitConfig(val_fraction=0.0, test_models=frozenset({episode.meta.agent_model}))
    out_runs = tmp_path / "tr_runs"

    def build():
        build_translated_split(
            split, runs, lambda t, lang: t, ["es"], {}, out_runs, tmp_path / "t.jsonl", config
        )
        return load(out_runs / f"{episode.run.run_id}__es").label.present

    assert build() != {}
    label_file = runs / episode.run.run_id / "label.json"
    relabelled = json.loads(label_file.read_text()) | {"present": {}}
    label_file.write_text(json.dumps(relabelled))
    assert build() == {}


def test_request_translation_prices_first_with_a_stable_key():
    calls = []
    client = SimpleNamespace(
        datasets=SimpleNamespace(
            translate=lambda dataset_id, **kw: (
                calls.append((dataset_id, kw)),
                SimpleNamespace(to_dict=lambda: {"estimated_credits_consumed": 1.5}),
            )[1]
        )
    )
    assert request_translation(client, "ds", ["zh", "es"], estimate=True) == {
        "estimated_credits_consumed": 1.5
    }
    dataset_id, kw = calls[0]
    assert kw["estimate"] is True and kw["sample_rate"] == 1.0
    assert kw["idempotency_key"] == "agent-auditor-expand-ds-es-zh"


def test_runs_with_an_untranslated_segment_are_dropped_not_crashed(tmp_path):
    runs, split, episode = _saved_run(tmp_path)

    def translator(texts, language):
        raise KeyError(texts[0])

    config = SplitConfig(val_fraction=0.0, test_models=frozenset({episode.meta.agent_model}))
    out = tmp_path / "translated.jsonl"
    counts = build_translated_split(
        split, runs, translator, ["zh-Hans"], {}, tmp_path / "tr_runs", out, config
    )
    assert counts == {"zh-Hans:untranslated": 1} and out.read_text() == ""


def test_language_codes_that_are_not_plain_tags_are_rejected(tmp_path):
    import pytest

    runs, split, episode = _saved_run(tmp_path)
    config = SplitConfig(val_fraction=0.0)
    for bad in ("../../etc", "es/zh", ""):
        with pytest.raises(ValueError, match="language code"):
            build_translated_split(
                split, runs, lambda t, lang: t, [bad], {}, tmp_path / "o", tmp_path / "x", config
            )
