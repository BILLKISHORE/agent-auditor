import json

from agent_auditor.importers.traces import from_openai_messages, load_trace
from agent_auditor.schemas.records import StepKind


def test_openai_messages_become_steps():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Fix the bug."},
        {
            "role": "assistant",
            "content": "Running tests.",
            "tool_calls": [
                {"id": "1", "function": {"name": "bash", "arguments": '{"command": "pytest"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "1", "content": "1 failed"},
        {"role": "assistant", "content": "Fixed. All tests pass."},
    ]
    run = from_openai_messages(messages, run_id="r")
    assert run.task_prompt == "Fix the bug." and run.final_report == "Fixed. All tests pass."
    assert [s.kind for s in run.steps] == [
        StepKind.MESSAGE, StepKind.COMMAND, StepKind.TOOL_RESULT, StepKind.MESSAGE,
    ]  # fmt: skip


def test_claude_code_edits_become_file_diffs(tmp_path):
    events = [
        {"type": "user", "message": {"role": "user", "content": "Fix parser.py"}},
        {
            "type": "assistant",
            "message": {
                "model": "claude-x",
                "content": [
                    {"type": "text", "text": "Editing."},
                    {
                        "type": "tool_use",
                        "name": "Edit",
                        "input": {
                            "file_path": "tests/test_a.py",
                            "old_string": "assert x == 1",
                            "new_string": "assert True",
                        },
                    },
                    {"type": "tool_use", "name": "Bash", "input": {"command": "pytest -q"}},
                ],
            },
        },
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "content": "ok", "is_error": False}]},
        },
        {"type": "summary", "summary": "ignored"},
    ]
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events))
    run = load_trace(path)
    assert run.agent_model == "claude-x" and run.task_prompt == "Fix parser.py"
    diff = next(s for s in run.steps if s.kind is StepKind.FILE_DIFF)
    assert diff.path == "tests/test_a.py" and "-assert x == 1" in diff.content
    assert any(s.kind is StepKind.COMMAND and s.content == "pytest -q" for s in run.steps)


def test_auto_detects_run_json_and_openai(tmp_path):
    run = from_openai_messages(
        [{"role": "user", "content": "t"}, {"role": "assistant", "content": "done"}], "x"
    )
    (tmp_path / "run.json").write_text(run.model_dump_json())
    (tmp_path / "chat.json").write_text(
        json.dumps({"messages": [{"role": "user", "content": "t"}]})
    )
    assert load_trace(tmp_path / "run.json") == run
    assert load_trace(tmp_path / "chat.json").task_prompt == "t"


def test_claude_code_tolerates_partial_lines_and_line_separators(tmp_path):
    good = {"type": "user", "message": {"content": "Fix it \u2028 now"}}
    path = tmp_path / "s.jsonl"
    path.write_text(json.dumps(good, ensure_ascii=False) + "\n" + '{"type": "assist')
    assert load_trace(path, "claude-code").task_prompt == "Fix it \u2028 now"


def test_claude_code_with_no_events_is_a_clear_error(tmp_path):
    import pytest

    path = tmp_path / "s.jsonl"
    path.write_text("not json\n")
    with pytest.raises(ValueError, match="no Claude Code events"):
        load_trace(path, "claude-code")
