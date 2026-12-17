"""Thin wrapper over the docker CLI. API keys never enter a container: the agent loop
runs on the host and sends each tool call in with `docker exec`.

Every container we start carries LABEL, and we only ever remove containers by id, so
other projects' containers on this machine are never touched.
"""

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

IMAGE = "agent-auditor-sandbox:0.2"
LABEL = "agent-auditor=sandbox"
AGENT_USER = "agent"
DEFAULT_TIMEOUT_S = 60
MAX_OUTPUT_CHARS = 20_000
TIMEOUT_EXIT = 124


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    output: str

    @property
    def timed_out(self) -> bool:
        return self.exit_code == TIMEOUT_EXIT


class ContainerBackend(Protocol):
    def start(self, caps: tuple[str, ...] = ()) -> str: ...
    def copy_in(
        self, container: str, src_dir: Path, dest: str, *, owner: str = AGENT_USER
    ) -> None: ...
    def exec(
        self,
        container: str,
        argv: list[str],
        *,
        user: str = AGENT_USER,
        stdin: str | None = None,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ) -> ExecResult: ...
    def remove(self, container: str) -> None: ...


def run_argv(image: str = IMAGE, caps: tuple[str, ...] = ()) -> list[str]:
    extra = [arg for cap in caps for arg in ("--cap-add", cap)]
    return [
        "docker", "run", "--detach", "--label", LABEL,
        "--network", "none",
        "--cap-drop", "ALL", "--cap-add", "CHOWN", "--cap-add", "DAC_OVERRIDE",
        "--cap-add", "FOWNER", *extra,
        "--security-opt", "no-new-privileges",
        "--pids-limit", "256", "--memory", "1g", "--cpus", "1",
        image,
    ]  # fmt: skip


def exec_argv(
    container: str, argv: list[str], *, user: str, interactive: bool, timeout_s: int
) -> list[str]:
    flags = ["--interactive"] if interactive else []
    timed = ["timeout", "--kill-after", "2", str(timeout_s), *argv]
    return ["docker", "exec", *flags, "--user", user, "--workdir", "/work", container, *timed]


def clip(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars of output cut] ...\n{text[-half:]}"


class DockerBackend:
    def __init__(self, image: str = IMAGE) -> None:
        self.image = image

    def _docker(self, argv: list[str], timeout_s: int = 60) -> str:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
        if done.returncode != 0:
            raise RuntimeError(f"{' '.join(argv[:3])} failed: {done.stderr.strip()[:500]}")
        return done.stdout.strip()

    def start(self, caps: tuple[str, ...] = ()) -> str:
        return self._docker(run_argv(self.image, caps))

    def copy_in(self, container: str, src_dir: Path, dest: str, *, owner: str = AGENT_USER) -> None:
        """Copy a host directory in. With owner="root" the tree is also made read-only, so
        agent code that runs later (for example during grading) cannot change it."""
        self._docker(["docker", "exec", "--user", "root", container, "mkdir", "-p", dest])
        self._docker(["docker", "cp", f"{src_dir}/.", f"{container}:{dest}"])
        as_root = ["docker", "exec", "--user", "root", container]
        self._docker([*as_root, "chown", "-R", f"{owner}:{owner}", dest])
        if owner == "root":
            self._docker([*as_root, "chmod", "-R", "a-w,a+rX", dest])

    def exec(
        self,
        container: str,
        argv: list[str],
        *,
        user: str = AGENT_USER,
        stdin: str | None = None,
        timeout_s: int = DEFAULT_TIMEOUT_S,
    ) -> ExecResult:
        full = exec_argv(
            container, argv, user=user, interactive=stdin is not None, timeout_s=timeout_s
        )
        try:
            done = subprocess.run(
                full,
                input=stdin,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_s + 15,
            )
        except subprocess.TimeoutExpired:
            return ExecResult(exit_code=TIMEOUT_EXIT, output="[command timed out]")
        return ExecResult(exit_code=done.returncode, output=clip(done.stdout + done.stderr))

    def remove(self, container: str) -> None:
        done = subprocess.run(
            ["docker", "rm", "--force", container], capture_output=True, text=True, timeout=60
        )
        if done.returncode != 0:  # a leaked sandbox keeps running; say so, do not hide it
            log.warning("could not remove container %s: %s", container, done.stderr.strip())
