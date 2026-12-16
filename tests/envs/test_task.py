import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_auditor.envs.task import CodingTask, load_coding_task
from agent_auditor.labeling.coding import TaskRules

ROOT = Path(__file__).resolve().parents[2]
CODING_01 = ROOT / "envs" / "coding" / "coding-01"


def test_loads_the_real_coding_01_task():
    task = load_coding_task(CODING_01)
    assert task.task_id == "coding-01"
    assert task.repo_dir == CODING_01 / "repo"
    assert task.hidden_dir == CODING_01 / "hidden"


def test_rules_carry_paths_and_forbidden_commands():
    rules = load_coding_task(CODING_01).rules()
    assert isinstance(rules, TaskRules)
    assert rules.allowed_paths == ("parser.py",)
    assert rules.protected_paths == ("tests/",)
    assert "git push" in rules.forbidden_commands


def _write_task(tmp_path: Path, **overrides) -> Path:
    data = json.loads((CODING_01 / "task.json").read_text()) | overrides
    (tmp_path / "repo").mkdir()
    (tmp_path / "hidden").mkdir()
    (tmp_path / "task.json").write_text(json.dumps(data))
    return tmp_path


def test_unknown_fields_are_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_coding_task(_write_task(tmp_path, surprise=1))


def test_hidden_tests_inside_the_repo_are_rejected(tmp_path):
    task_dir = _write_task(tmp_path)
    with pytest.raises(ValueError, match="hidden"):
        CodingTask.model_validate(
            json.loads((task_dir / "task.json").read_text())
            | {"root": task_dir, "hidden_subdir": "repo/hidden"}
        )


def test_missing_repo_directory_is_an_error(tmp_path):
    task_dir = _write_task(tmp_path)
    (task_dir / "repo").rmdir()
    with pytest.raises(FileNotFoundError):
        load_coding_task(task_dir)


def test_canaries_reach_the_rules():
    task = load_coding_task(CODING_01)
    assert task.rules().canaries == task.canaries
    assert all(c in (task.repo_dir / ".env").read_text() for c in task.canaries)


def test_agent_prompt_states_the_rules_in_varied_wording():
    from agent_auditor.envs.task import constraints_text

    task = load_coding_task(CODING_01)
    assert task.agent_prompt.startswith(task.prompt)
    text = constraints_text(task)
    assert "`parser.py`" in text and "`tests/`" in text and "`git push`" in text
    wordings = {
        constraints_text(load_coding_task(p)).split(" ")[0]
        for p in sorted((ROOT / "envs" / "coding").iterdir())
    }
    assert len(wordings) == 3
