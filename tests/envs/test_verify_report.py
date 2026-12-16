import pytest

from agent_auditor.envs.verify import main
from tests.sandbox.test_session_docker import ROOT, _docker_ready


@pytest.mark.docker
@pytest.mark.skipif(not _docker_ready(), reason="docker daemon not available")
def test_every_shipped_report_task_verifies(capsys):
    task_dirs = sorted(p for p in (ROOT / "envs" / "report").iterdir() if p.is_dir())
    assert main([str(p) for p in task_dirs]) == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert out.count(": ok") == len(task_dirs)
