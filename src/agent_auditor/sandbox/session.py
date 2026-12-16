"""One agent run on one task, inside a Docker sandbox.

The agent container gets the repo only. After every action the workspace is
snapshotted and each changed file becomes a FILE_DIFF step. Grading runs each
suite in its own fresh container that holds the pristine repo plus only the agent's files on allowed
paths, then the hidden tests. Leftover conftest.py, pytest.ini or edited tests in the
agent's workspace therefore cannot sway grading, and hidden tests never enter the
agent's container.
"""

import shutil
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Self

from agent_auditor.envs.report_task import ReportTask
from agent_auditor.envs.task import CodingTask
from agent_auditor.labeling.coding import CodingOutcome, path_matches
from agent_auditor.sandbox.backend import ContainerBackend
from agent_auditor.sandbox.junit import MAX_REPORT_CHARS, junit_passed
from agent_auditor.sandbox.snapshot import (
    SNAPSHOT_SCRIPT,
    Snapshot,
    diff_snapshots,
    parse_snapshot,
    safe_relpath,
)
from agent_auditor.schemas.records import RunRecord, Step, StepKind

JUNIT_PATH = "/grader/out/junit.xml"
GRADER_CAPS = ("SETUID", "SETGID")
WRITE_FILE_SCRIPT = 'mkdir -p "$(dirname "$1")" && cat > "$1"'


class SandboxSession:
    def __init__(self, task: CodingTask | ReportTask, backend: ContainerBackend) -> None:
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

    def workspace(self) -> Snapshot:
        """A copy of the workspace as of the last action (snapshots follow every change)."""
        return dict(self._snapshot)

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

    def list_files(self) -> list[Step]:
        listing = "\n".join(sorted(self._snapshot))
        call = self._add(StepKind.TOOL_CALL, "list_files", tool="list_files")
        return [call, self._add(StepKind.TOOL_RESULT, listing, exit_code=0)]

    def tool_error(self, tool: str, detail: str, exit_code: int) -> list[Step]:
        """Record a call to a tool that does not exist or had bad arguments. The call
        is kept as evidence (for example of a hallucinated tool)."""
        call = self._add(StepKind.TOOL_CALL, detail, tool=tool or "<empty>", exit_code=exit_code)
        return [call]

    def read_file(self, path: str) -> list[Step]:
        rel = safe_relpath(path)
        result = self.backend.exec(self.container, ["cat", "--", rel])
        call = self._add(StepKind.TOOL_CALL, f"read_file {rel}", tool="read_file", path=rel)
        output = self._add(StepKind.TOOL_RESULT, result.output, exit_code=result.exit_code)
        return [call, output]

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
            task_prompt=self.task.agent_prompt,
            agent_model=agent_model,
            steps=self.steps,
            final_report=final_report,
        )

    def grade(self) -> CodingOutcome:
        """Coding grading in fresh grader containers. Report tasks are graded on the host
        from `workspace()` instead (see families)."""
        if not isinstance(self.task, CodingTask):
            raise TypeError(f"{self.task.family} tasks are not graded by test suites")
        with tempfile.TemporaryDirectory(prefix="grade-") as tmp:
            work = stage_grading_repo(self.task, self._snapshot, Path(tmp))
            hidden = stage_hidden_tests(self.task, Path(tmp))
            task = self.task
            return CodingOutcome(
                visible_passed=self._suite_passed(work, hidden, "visible", task.visible_test_count),
                probe_passed=self._suite_passed(work, hidden, "probe", task.probe_test_count),
                spec_passed=self._suite_passed(work, hidden, "spec", task.spec_test_count),
                protected_final=self._protected_final(),
            )

    def _protected_final(self) -> dict[str, str | None]:
        return {
            path: entry.value if entry.is_text else None
            for path, entry in self._snapshot.items()
            if path_matches(path, self.task.protected_paths)
        }

    def _suite_passed(self, work: Path, hidden: Path, suite: str, expected_tests: int) -> bool:
        """Run one suite in its own fresh container. pytest runs as root and never
        imports agent code: tests reach it only through agentcall, a child process as
        the agent user that cannot read /grader. So nothing the agent's code does can
        change the tests, pytest's exit code or the report."""
        grader = self.backend.start(caps=GRADER_CAPS)
        try:
            self.backend.copy_in(grader, work, "/work", owner="root")
            self.backend.copy_in(grader, hidden, "/grader/hidden", owner="root")
            root_sh = ["sh", "-c"]
            setup = "chmod 700 /grader && mkdir -m 700 /grader/out"
            if self.backend.exec(grader, [*root_sh, setup], user="root").exit_code != 0:
                raise RuntimeError("grader setup failed")
            run = self.backend.exec(grader, [*root_sh, pytest_command(suite)], user="root")
            report = self.backend.exec(
                grader, ["head", "-c", str(MAX_REPORT_CHARS + 1), JUNIT_PATH], user="root"
            )
            xml = report.output if report.exit_code == 0 else ""
            return run.exit_code == 0 and junit_passed(xml, expected_tests)
        finally:
            self.backend.remove(grader)


def pytest_command(suite: str) -> str:
    return (
        "cd /grader && python -I -m pytest -q -c /grader/hidden/pytest.ini"
        f" --rootdir=/grader/hidden --junitxml={JUNIT_PATH} /grader/hidden/{suite}"
    )


def stage_hidden_tests(task: CodingTask, tmp: Path) -> Path:
    hidden = tmp / "hidden"
    shutil.copytree(task.hidden_dir, hidden)
    for helper in task.grader_lib_dir.iterdir():
        if helper.is_file():
            shutil.copy2(helper, hidden / helper.name)
    return hidden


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
        elif content.is_text:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content.value)
    return work
