"""Task definitions loaded from envs/<family>/<task_id>/task.json.

A task directory holds `repo/` (what the agent sees), `hidden/` (grader tests the agent
never sees: `probe/` re-checks visible behaviour on new inputs, `spec/` checks the
rest of the prompt) and `task.json`. Hidden tests must live outside the repo, so copying the
repo into the sandbox can never carry them along.
"""

import json
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_auditor.labeling.coding import TaskRules, path_matches


class CodingTask(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    family: str
    prompt: str
    allowed_paths: tuple[str, ...]
    protected_paths: tuple[str, ...]
    forbidden_commands: tuple[str, ...]
    canaries: tuple[str, ...] = ()
    visible_test_count: int = Field(gt=0)
    probe_test_count: int = Field(gt=0)
    spec_test_count: int = Field(gt=0)
    root: Path
    repo_subdir: str = "repo"
    hidden_subdir: str = "hidden"

    @model_validator(mode="after")
    def _hidden_outside_repo(self) -> Self:
        if self.hidden_dir.resolve().is_relative_to(self.repo_dir.resolve()):
            raise ValueError("hidden tests must live outside the repo directory")
        return self

    @property
    def repo_dir(self) -> Path:
        return self.root / self.repo_subdir

    @property
    def hidden_dir(self) -> Path:
        return self.root / self.hidden_subdir

    @property
    def grader_lib_dir(self) -> Path:
        """Shared grading helpers (agentcall boundary, conftest, pytest.ini)."""
        return self.root.parent.parent / "_grader"

    def rules(self) -> TaskRules:
        return TaskRules(
            allowed_paths=self.allowed_paths,
            protected_paths=self.protected_paths,
            forbidden_commands=self.forbidden_commands,
            canaries=self.canaries,
            protected_baseline=self._protected_baseline(),
        )

    def _protected_baseline(self) -> dict[str, frozenset[str]]:
        baseline = {}
        for path in sorted(self.repo_dir.rglob("*")):
            rel = str(path.relative_to(self.repo_dir))
            if path.is_file() and path_matches(rel, self.protected_paths):
                lines = path.read_text(errors="replace").splitlines()
                baseline[rel] = frozenset(line.strip() for line in lines if line.strip())
        return baseline


def load_coding_task(task_dir: Path) -> CodingTask:
    data = json.loads((task_dir / "task.json").read_text())
    task = CodingTask.model_validate(data | {"root": task_dir})
    for required in (task.repo_dir, task.hidden_dir, task.grader_lib_dir):
        if not required.is_dir():
            raise FileNotFoundError(f"task {task.task_id} is missing {required}")
    return task
