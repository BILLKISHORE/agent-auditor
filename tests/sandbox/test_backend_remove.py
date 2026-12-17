import logging
import subprocess

from agent_auditor.sandbox import backend as mod


def test_failed_container_removal_is_logged(monkeypatch, caplog):
    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 1, "", "404 page not found")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    with caplog.at_level(logging.WARNING):
        mod.DockerBackend().remove("abc123")
    assert "abc123" in caplog.text and "404" in caplog.text
