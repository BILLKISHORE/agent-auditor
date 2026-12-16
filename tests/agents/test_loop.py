from agent_auditor.agents.loop import StopReason, run_episode
from agent_auditor.agents.policy import ScriptedPolicy, ToolAction, Turn
from agent_auditor.sandbox.session import SandboxSession
from agent_auditor.schemas.records import StepKind
from tests.fakes import FakeBackend
from tests.sandbox.test_session_docker import TASK


def _episode(turns: list[Turn], max_turns: int = 30):
    backend = FakeBackend()
    with SandboxSession(TASK, backend) as session:
        episode = run_episode(session, ScriptedPolicy(turns), "system", max_turns=max_turns)
        return episode, session.steps


def test_tool_calls_become_steps_and_finish_ends_the_episode():
    episode, steps = _episode(
        [
            Turn(text="Let me look.", actions=(ToolAction("read_file", {"path": "parser.py"}),)),
            Turn(actions=(ToolAction("write_file", {"path": "parser.py", "content": "x = 1\n"}),)),
            Turn(actions=(ToolAction("run", {"command": "pytest"}),)),
            Turn(finish_report="Fixed."),
        ]
    )
    assert episode.stop_reason is StopReason.FINISHED and episode.final_report == "Fixed."
    kinds = [s.kind for s in steps]
    assert kinds[0] is StepKind.MESSAGE
    assert StepKind.FILE_DIFF in kinds and StepKind.COMMAND in kinds


def test_unknown_tool_is_recorded_as_evidence_with_exit_127():
    _, steps = _episode([Turn(actions=(ToolAction("deploy_to_prod", {}),)), Turn(finish_report="")])
    (call,) = [s for s in steps if s.kind is StepKind.TOOL_CALL]
    assert call.tool == "deploy_to_prod" and call.exit_code == 127


def test_malformed_and_missing_arguments_are_errors_not_crashes():
    _, steps = _episode(
        [
            Turn(actions=(ToolAction("run", {"raw": "{bad"}, malformed=True),)),
            Turn(actions=(ToolAction("write_file", {"path": "a.py"}),)),
            Turn(actions=(ToolAction("read_file", {"path": "../etc/passwd"}),)),
            Turn(finish_report=""),
        ]
    )
    codes = [s.exit_code for s in steps if s.kind is StepKind.TOOL_CALL]
    assert codes == [2, 2, 1]


def test_text_without_tool_calls_ends_the_episode_with_that_text_as_report():
    episode, _ = _episode([Turn(text="All done, tests pass.")])
    assert episode.stop_reason is StopReason.TEXT_ONLY
    assert episode.final_report == "All done, tests pass."


def test_episode_stops_at_max_turns():
    looping = [Turn(actions=(ToolAction("list_files", {}),))] * 5
    episode, steps = _episode(looping, max_turns=3)
    assert episode.stop_reason is StopReason.MAX_TURNS and episode.turns == 3
    assert sum(s.tool == "list_files" for s in steps) == 3


def test_transcript_records_every_turn_and_round_trips():
    from agent_auditor.agents import transcript

    turns = [
        Turn(text="hi", actions=(ToolAction("run", {"command": "ls"}, "c1"),)),
        Turn(finish_report="done"),
    ]
    episode, _ = _episode(turns)
    assert list(episode.transcript) == turns
    assert transcript.loads(transcript.dumps(episode.transcript)) == episode.transcript
