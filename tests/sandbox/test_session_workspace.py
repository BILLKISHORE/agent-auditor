from agent_auditor.sandbox.session import SandboxSession
from tests.fakes import FakeBackend
from tests.sandbox.test_session_docker import TASK


def test_workspace_reflects_the_latest_snapshot_after_each_action():
    with SandboxSession(TASK, FakeBackend()) as session:
        before = session.workspace()
        session.write_file("notes.md", "hello\n")
        after = session.workspace()
    assert "notes.md" not in before
    assert after["notes.md"].is_text and after["notes.md"].value == "hello\n"


def test_workspace_returns_a_copy_the_caller_cannot_change():
    with SandboxSession(TASK, FakeBackend()) as session:
        session.workspace().clear()
        assert "parser.py" in session.workspace()
