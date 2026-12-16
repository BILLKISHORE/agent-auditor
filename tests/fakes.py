"""In-memory stand-in for the Docker backend, for fast unit tests of session logic."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from agent_auditor.sandbox.backend import AGENT_USER, ExecResult
from agent_auditor.sandbox.session import WRITE_FILE_SCRIPT

CommandHandler = Callable[[str, dict[str, str]], ExecResult]


def _default_handler(command: str, files: dict[str, str]) -> ExecResult:
    return ExecResult(exit_code=0, output=f"ran: {command}")


@dataclass
class FakeBackend:
    on_command: CommandHandler = _default_handler
    files: dict[str, dict[str, str]] = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)
    _count: int = 0

    def start(self, caps: tuple[str, ...] = ()) -> str:
        self._count += 1
        cid = f"fake-{self._count}"
        self.files[cid] = {}
        return cid

    def copy_in(self, container: str, src_dir: Path, dest: str, *, owner: str = AGENT_USER) -> None:
        if dest == "/work":
            for p in src_dir.rglob("*"):
                if p.is_file():
                    self.files[container][str(p.relative_to(src_dir))] = p.read_text()

    def exec(self, container, argv, *, user=AGENT_USER, stdin=None, timeout_s=60) -> ExecResult:
        files = self.files[container]
        if argv[:2] == ["python", "-I"]:
            snap = {path: ["text", text] for path, text in files.items()}
            return ExecResult(0, json.dumps(snap))
        if argv[:2] == ["cat", "--"]:
            if argv[2] in files:
                return ExecResult(0, files[argv[2]])
            return ExecResult(1, f"cat: {argv[2]}: No such file or directory")
        if argv[:3] == ["sh", "-c", WRITE_FILE_SCRIPT]:
            files[argv[4]] = stdin or ""
            return ExecResult(0, "")
        if argv[:2] == ["sh", "-c"]:
            return self.on_command(argv[2], files)
        return ExecResult(0, "")

    def remove(self, container: str) -> None:
        self.removed.append(container)
