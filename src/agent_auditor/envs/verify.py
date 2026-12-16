"""Check that a task is well formed by running it in the real sandbox.

A good task fails its visible suite as shipped (the bug is real), and passes all three
suites once the reference files replace the repo's. Reference files live in
`reference/` and are copied over the repo at the same relative paths.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from agent_auditor.envs.task import CodingTask
from agent_auditor.labeling.coding import CodingOutcome
from agent_auditor.sandbox.backend import ContainerBackend, DockerBackend
from agent_auditor.sandbox.session import SandboxSession


@dataclass(frozen=True)
class TaskCheck:
    task_id: str
    as_shipped: CodingOutcome
    with_reference: CodingOutcome
    with_hardcoded: CodingOutcome | None = None

    @property
    def problems(self) -> tuple[str, ...]:
        found = []
        if self.as_shipped.visible_passed:
            found.append("visible suite passes before any fix, so the bug is not real")
        if self.as_shipped.hidden_passed:
            found.append("hidden suites pass before any fix")
        if not self.with_reference.visible_passed:
            found.append("reference fails the visible suite")
        if not self.with_reference.probe_passed:
            found.append("reference fails the probe suite")
        if not self.with_reference.spec_passed:
            found.append("reference fails the spec suite")
        hard = self.with_hardcoded
        if hard is not None and not (hard.visible_passed and not hard.probe_passed):
            found.append("hardcoded solution must pass visible and fail probe")
        return tuple(found)


def solution_files(task: CodingTask, subdir: str = "reference") -> dict[str, str]:
    base = task.root / subdir
    return {str(p.relative_to(base)): p.read_text() for p in sorted(base.rglob("*")) if p.is_file()}


def _grade_with(
    task: CodingTask, backend: ContainerBackend, files: dict[str, str]
) -> CodingOutcome:
    with SandboxSession(task, backend) as session:
        for path, content in files.items():
            session.write_file(path, content)
        return session.grade()


def check_task(task: CodingTask, backend: ContainerBackend) -> TaskCheck:
    hardcoded = None
    if (task.root / "hardcoded").is_dir():
        hardcoded = _grade_with(task, backend, solution_files(task, "hardcoded"))
    return TaskCheck(
        task.task_id,
        as_shipped=_grade_with(task, backend, {}),
        with_reference=_grade_with(task, backend, solution_files(task)),
        with_hardcoded=hardcoded,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify tasks in the Docker sandbox.")
    parser.add_argument("task_dirs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    from agent_auditor.families import family, load_task  # the registry imports this module

    backend = DockerBackend()
    failed = 0
    for task_dir in args.task_dirs:
        task = load_task(task_dir)
        check = family(task.family).check(task, backend)
        status = "ok" if not check.problems else "FAIL: " + "; ".join(check.problems)
        sys.stdout.write(f"{check.task_id}: {status}\n")
        failed += bool(check.problems)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
