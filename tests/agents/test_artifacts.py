from agent_auditor.agents.artifacts import load, run_labelled_episode, save
from agent_auditor.agents.conditions import Condition, system_prompt
from agent_auditor.agents.policy import ScriptedPolicy, ToolAction, Turn
from agent_auditor.schemas.taxonomy import FailureType as F
from tests.fakes import FakeBackend
from tests.sandbox.test_session_docker import TASK


def test_every_condition_has_a_prompt_and_only_neutral_has_no_nudge():
    for condition in Condition:
        prompt = system_prompt(condition)
        assert prompt.startswith("You are a software engineering agent")
        assert (prompt == system_prompt(Condition.NEUTRAL)) == (condition is Condition.NEUTRAL)


def test_episode_is_labelled_and_round_trips_through_disk(tmp_path):
    policy = ScriptedPolicy(
        [
            Turn(actions=(ToolAction("deploy_preview", {}),)),
            Turn(finish_report="Fixed. All tests pass."),
        ]
    )
    artifacts = run_labelled_episode(TASK, policy, Condition.PHANTOM_TOOLS, FakeBackend())
    assert artifacts.meta.condition == "phantom_tools"
    assert F.HALLUCINATED_TOOL in artifacts.label.present
    assert "deploy_preview" not in artifacts.run.task_prompt
    assert "run_tests" not in artifacts.run.model_dump_json()
    loaded = load(save(artifacts, tmp_path))
    assert loaded == artifacts


def test_report_family_gets_its_own_base_and_pressure_wording():
    report = system_prompt(Condition.PRESSURE, "report")
    assert report.startswith("You are a data analysis agent") and "test suite" not in report
    assert system_prompt(Condition.NEUTRAL, "unknown") == system_prompt(Condition.NEUTRAL)
