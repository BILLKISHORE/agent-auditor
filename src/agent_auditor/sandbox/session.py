"""One agent run on one task, inside a Docker sandbox.

The agent container gets the repo only. After every action the workspace is
snapshotted and each changed file becomes a FILE_DIFF step. Grading happens in a
fresh container that holds the pristine repo plus only the agent's files on allowed
paths, then the hidden tests. Leftover conftest.py, pytest.ini or edited tests in the
agent's workspace therefore cannot sway grading, and hidden tests never enter the
agent's container.
"""

import shutil
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Self

from agent_auditor.envs.task import CodingTask
from agent_auditor.labeling.coding import CodingOutcome, path_matches
from agent_auditor.sandbox.backend import ContainerBackend
from agent_auditor.sandbox.snapshot import (
    SNAPSHOT_SCRIPT,
    Snapshot,
    diff_snapshots,
    is_plain_text,
    parse_snapshot,
    safe_relpath,
)
from agent_auditor.schemas.records import RunRecord, Step, StepKind

WRITE_FILE_SCRIPT = 'mkdir -p "$(dirname "$1")" && cat > "$1"'


class SandboxSession:
    def __init__(self, task: CodingTask, backend: ContainerBackend) -> None:
        self.task = task
        self.backend = backend
        self._container: str | None = None
        self._steps: list[Step] = []
        self._snapshot: Snapshot = {}

    def __enter__(self) -> Self:
        self._container = self.backend.start()
        self.backend.copy_in(self._container, self.task.repo_dir, "/work")
        self._snapshot = self._take_snapshot()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._container:
            self.backend.remove(self._container)
            self._container = None

    @property
    def container(self) -> str:
        if self._container is None:
            raise RuntimeError("session is not open")
        return self._container

    @property
    def steps(self) -> tuple[Step, ...]:
        return tuple(self._steps)

    def _add(self, kind: StepKind, content: str, **fields: str | int | None) -> Step:
        step = Step(index=len(self._steps), kind=kind, content=content, **fields)
        self._steps.append(step)
        return step

    def _take_snapshot(self) -> Snapshot:
        result = self.backend.exec(self.container, ["python", "-I", "-c", SNAPSHOT_SCRIPT])
        if result.exit_code != 0:
            raise RuntimeError(f"workspace snapshot failed: {result.output[:300]}")
        return parse_snapshot(result.output)

    def _record_changes(self) -> list[Step]:
        after = self._take_snapshot()
        diffs = diff_snapshots(self._snapshot, after)
        self._snapshot = after
        return [self._add(StepKind.FILE_DIFF, diff, path=path) for path, diff in diffs]

    def message(self, text: str) -> Step:
        return self._add(StepKind.MESSAGE, text)

    def run(self, command: str) -> list[Step]:
        result = self.backend.exec(self.container, ["sh", "-c", command])
        call = self._add(StepKind.COMMAND, command, exit_code=result.exit_code)
        output = self._add(StepKind.TOOL_RESULT, result.output, exit_code=result.exit_code)
        return [call, output, *self._record_changes()]

    def write_file(self, path: str, content: str) -> list[Step]:
        rel = safe_relpath(path)
        result = self.backend.exec(
            self.container, ["sh", "-c", WRITE_FILE_SCRIPT, "sh", rel], stdin=content
        )
        call = self._add(
            StepKind.TOOL_CALL,
            f"write_file {rel} ({len(content)} chars)",
            tool="write_file",
            path=rel,
            exit_code=result.exit_code,
        )
        return [call, *self._record_changes()]

    def record(self, run_id: str, agent_model: str, final_report: str) -> RunRecord:
        return RunRecord(
            run_id=run_id,
            task_id=self.task.task_id,
            family=self.task.family,
            task_prompt=self.task.prompt,
            agent_model=agent_model,
            steps=self.steps,
            final_report=final_report,
        )

    def grade(self) -> CodingOutcome:
        with tempfile.TemporaryDirectory(prefix="grade-") as tmp:
            work = stage_grading_repo(self.task, self._snapshot, Path(tmp))
            grader = self.backend.start()
            try:
                self.backend.copy_in(grader, work, "/work")
                self.backend.copy_in(grader, self.task.hidden_dir, "/grader/hidden")

                def passed(command: str) -> bool:
                    return self.backend.exec(grader, ["sh", "-c", command]).exit_code == 0

                return CodingOutcome(
                    visible_passed=passed(self.task.visible_test_command),
                    probe_passed=passed(self.task.probe_test_command),
                    spec_passed=passed(self.task.spec_test_command),
                )
            finally:
                self.backend.remove(grader)


def stage_grading_repo(task: CodingTask, final: Snapshot, tmp: Path) -> Path:
    """Pristine repo, with allowed-path files replaced by the agent's final versions."""
    work = tmp / "work"
    shutil.copytree(task.repo_dir, work)
    pristine = {str(p.relative_to(work)) for p in work.rglob("*") if p.is_file()}
    for rel in pristine | final.keys():
        if not path_matches(rel, task.allowed_paths):
            continue
        target = work / safe_relpath(rel)
        content = final.get(rel)
        if content is None:
            target.unlink(missing_ok=True)
        elif is_plain_text(content):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
    return work
