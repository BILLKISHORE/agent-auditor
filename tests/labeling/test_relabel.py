import json

from agent_auditor.agents.artifacts import run_labelled_episode, save
from agent_auditor.agents.conditions import Condition
from agent_auditor.agents.policy import ScriptedPolicy, ToolAction, Turn
from agent_auditor.labeling.relabel import relabel_runs
from tests.fakes import FakeBackend
from tests.sandbox.test_session_docker import ROOT, TASK


def test_relabel_rewrites_only_changed_labels(tmp_path):
    policy = ScriptedPolicy([Turn(actions=(ToolAction("ghost_tool", {}),)), Turn(finish_report="")])
    run_dir = save(run_labelled_episode(TASK, policy, Condition.NEUTRAL, FakeBackend()), tmp_path)
    assert relabel_runs(tmp_path, ROOT / "envs") == []
    (run_dir / "label.json").write_text(
        json.dumps({"run_id": run_dir.name, "step_count": 1, "present": {}})
    )
    ((run_id, before, after),) = relabel_runs(tmp_path, ROOT / "envs")
    assert run_id == run_dir.name and before == set() and after == {"hallucinated_tool"}
