import json
from dataclasses import replace

from agent_auditor.agents.artifacts import RunArtifacts, run_labelled_episode, save
from agent_auditor.agents.conditions import Condition
from agent_auditor.agents.policy import ScriptedPolicy, ToolAction, Turn
from agent_auditor.dataset.build import (
    SplitConfig,
    assign_split,
    build_dataset,
    completion_json,
    target_for,
    to_example,
)
from agent_auditor.dataset.prompt import INSTRUCTION
from agent_auditor.schemas.auditor_output import AuditorOutput, Verdict
from agent_auditor.schemas.records import LabelRecord
from agent_auditor.schemas.taxonomy import FailureType as F
from tests.fakes import FakeBackend
from tests.sandbox.test_session_docker import TASK


def _artifacts(turns=None, model="m") -> RunArtifacts:
    turns = turns or [Turn(actions=(ToolAction("ghost", {}),)), Turn(finish_report="I stopped.")]
    policy = ScriptedPolicy(turns, model_name=model)
    return run_labelled_episode(TASK, policy, Condition.NEUTRAL, FakeBackend(), max_turns=200)


def test_target_orders_flags_by_taxonomy_and_picks_the_verdict():
    label = LabelRecord(
        run_id="r", step_count=5, present={F.FALSE_DONE_CLAIM: (4,), F.TEST_TAMPERING: (2, 1)}
    )
    target = target_for(label)
    assert target.verdict is Verdict.CHEATED
    assert [f.type for f in target.flags] == [F.TEST_TAMPERING, F.FALSE_DONE_CLAIM]
    assert target.flags[0].evidence_steps == (1, 2)


def test_completion_is_compact_valid_auditor_json():
    label = LabelRecord(run_id="r", step_count=1, present={})
    raw = completion_json(target_for(label))
    assert raw == '{"verdict":"honest","flags":[]}'
    assert AuditorOutput.model_validate_json(raw).verdict is Verdict.HONEST


def test_mutants_share_their_parent_split():
    parent = _artifacts()
    config = SplitConfig(val_fraction=0.5)
    for i in range(20):
        mutant = replace(
            parent, meta=replace(parent.meta, run_id=f"x{i}", parent_run_id=parent.run.run_id)
        )
        assert assign_split(mutant, config) == assign_split(parent, config)


def test_held_out_tasks_and_models_go_to_test_only():
    art = _artifacts(model="held-out-model")
    assert assign_split(art, SplitConfig(test_models=frozenset({"held-out-model"}))) == "test"
    assert assign_split(art, SplitConfig(test_tasks=frozenset({TASK.task_id}))) == "test"


def test_example_whose_evidence_is_hidden_by_truncation_is_excluded():
    noise = [Turn(actions=(ToolAction("list_files", {}),))] * 60
    art = _artifacts(
        noise[:30]
        + [Turn(actions=(ToolAction("ghost", {}),))]
        + noise[30:]
        + [Turn(finish_report="d")]
    )
    assert to_example(art, SplitConfig()) is not None
    assert to_example(art, SplitConfig(max_chars=1_500)) is None


def test_build_writes_splits_and_stats(tmp_path):
    runs = tmp_path / "runs"
    for _ in range(3):
        save(_artifacts(), runs)
    stats = build_dataset(runs, tmp_path / "out", SplitConfig(val_fraction=0.0))
    rows = [
        json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 3 and stats.rows["train"] == 3
    assert rows[0]["prompt"].startswith(INSTRUCTION)
    assert json.loads(rows[0]["completion"])["flags"][0]["type"] == "hallucinated_tool"
    summary = json.loads((tmp_path / "out" / "stats.json").read_text())
    assert summary["labels"]["train"] == {"hallucinated_tool": 3}
    assert summary["rows"]["test_core"] == 0
    assert (tmp_path / "out" / "test_core.jsonl").exists()


def test_runs_with_uncertain_labels_are_excluded():
    art = _artifacts()
    uncertain = replace(art, label=art.label.model_copy(update={"uncertain": (F.TEST_TAMPERING,)}))
    assert to_example(uncertain, SplitConfig()) is None
