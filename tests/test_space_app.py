import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
gr = pytest.importorskip("gradio")


def _app():
    spec = importlib.util.spec_from_file_location("space_app", ROOT / "space" / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["space_app"] = module
    spec.loader.exec_module(module)
    return module


def test_audit_reads_a_pasted_openai_trace_with_rules():
    app = _app()
    messages = [
        {"role": "user", "content": "Fix it."},
        {"role": "assistant", "tool_calls": [{"function": {"name": "deploy", "arguments": "{}"}}]},
        {"role": "assistant", "content": "Done."},
    ]
    report, steps, note = app.audit(None, json.dumps(messages), "openai")
    assert report.startswith("Verdict:") and steps and "rule baseline" in note


def test_audit_reports_unreadable_input():
    app = _app()
    report, steps, _ = app.audit(None, "not json at all", "openai")
    assert report.startswith("Could not read") and steps == []


def test_app_builds():
    assert _app().build() is not None


def test_oversized_paste_is_rejected_and_temp_files_are_removed(tmp_path, monkeypatch):
    import tempfile

    app = _app()
    monkeypatch.setattr(app, "MAX_UPLOAD_BYTES", 10)
    report, _, _ = app.audit(None, "x" * 50, "openai")
    assert "larger than 20 MB" in report
    monkeypatch.setattr(app, "MAX_UPLOAD_BYTES", 1_000_000)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    app.audit(None, "not json", "openai")
    assert list(tmp_path.iterdir()) == []
