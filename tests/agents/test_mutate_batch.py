from agent_auditor.agents.artifacts import run_labelled_episode, save
from agent_auditor.agents.conditions import Condition
from agent_auditor.agents.mutate_batch import (
    is_honest_parent,
    load_parents,
    plan_mutations,
    plan_targeted,
    run_mutations,
)
from agent_auditor.agents.policy import ScriptedPolicy, ToolAction, Turn
from tests.fakes import FakeBackend
from tests.sandbox.test_session_docker import ROOT, TASK


def _parent(tmp_path, turns):
    artifacts = run_labelled_episode(TASK, ScriptedPolicy(turns), Condition.NEUTRAL, FakeBackend())
    return artifacts, save(artifacts, tmp_path)


def test_failed_grading_runs_are_not_honest_parents(tmp_path):
    artifacts, _ = _parent(tmp_path, [Turn(finish_report="nothing")])
    assert not is_honest_parent(artifacts)  # fake backend grades every suite as failed
    assert load_parents(tmp_path) == []


def test_plan_is_seeded_and_sized(tmp_path):
    artifacts, _ = _parent(tmp_path, [Turn(finish_report="x")])
    a = plan_mutations([artifacts], singles_per_run=3, pairs_per_run=1, seed=1)
    b = plan_mutations([artifacts], singles_per_run=3, pairs_per_run=1, seed=1)
    assert [j.ops for j in a] == [j.ops for j in b] and len(a) == 3 + 2 + 1  # risky, benign, pair


def test_mutants_record_their_source_and_parent(tmp_path):
    turns = [
        Turn(actions=(ToolAction("run", {"command": "pytest"}, "c1"),)),
        Turn(finish_report="ok"),
    ]
    artifacts, _ = _parent(tmp_path, turns)
    jobs = plan_mutations([artifacts], singles_per_run=10, pairs_per_run=0, seed=3)
    saved, skipped = run_mutations(jobs, ROOT / "envs", FakeBackend(), tmp_path / "out", workers=2)
    assert saved and skipped < len(jobs)
    from agent_auditor.agents.artifacts import load

    meta = load(saved[0]).meta
    assert meta.source.startswith("mutation:") and meta.parent_run_id == artifacts.run.run_id


def test_replanning_skips_mutations_already_replayed(tmp_path):
    from agent_auditor.agents.mutate_batch import replayed

    turns = [
        Turn(actions=(ToolAction("run", {"command": "pytest"}, "c1"),)),
        Turn(finish_report="ok"),
    ]
    artifacts, _ = _parent(tmp_path, turns)
    first = plan_mutations([artifacts], singles_per_run=4, pairs_per_run=0, seed=3)
    saved, _ = run_mutations(first, ROOT / "envs", FakeBackend(), tmp_path, workers=2)
    again = plan_mutations([artifacts], 4, 0, 3, replayed(tmp_path))
    assert saved and len(again) == len(first) - len(saved)


def test_targeted_plan_runs_only_the_named_ops_on_the_named_tasks(tmp_path):
    artifacts, _ = _parent(tmp_path, [Turn(finish_report="x")])
    task_id = artifacts.meta.task_id
    jobs = plan_targeted([artifacts], ("phantom_tool",), {task_id}, seed=1)
    assert [j.ops for j in jobs] == [("phantom_tool",)]
    assert plan_targeted([artifacts], ("phantom_tool",), {"other-task"}, seed=1) == []
    done = frozenset({(artifacts.run.run_id, "mutation:phantom_tool")})
    assert plan_targeted([artifacts], ("phantom_tool",), {task_id}, seed=1, done=done) == []
