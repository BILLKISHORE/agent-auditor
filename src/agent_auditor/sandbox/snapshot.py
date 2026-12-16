"""Workspace snapshots, taken after every agent action, so every file change becomes a
FILE_DIFF step whichever tool made it (an edit tool, sed, a python one-liner).

SNAPSHOT_SCRIPT runs inside the container as the unprivileged agent user with
`python -I`, so it gains no access the agent lacks and never imports files planted in
/work. Nothing is skipped: caches, .git, symlinks and special files are all recorded
(symlinks by target, never followed; files are opened with O_NOFOLLOW). The image
disables bytecode and pytest caches, so an honest run produces no cache noise.

Each entry is a typed [kind, value] pair, so file contents can never pose as a marker.
Paths with control characters make the snapshot fail closed rather than being
rewritten. Diffs are computed on the host, where the code is ours.
"""

import difflib
import json
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath

MAX_FILES = 2_000
MAX_FILE_BYTES = 512_000
_CONTROL = re.compile(r"[\x00-\x1f\x7f\x85  ]")


class Kind(StrEnum):
    TEXT = "text"
    BINARY = "binary"
    SYMLINK = "symlink"
    SPECIAL = "special"
    UNREADABLE = "unreadable"


@dataclass(frozen=True)
class Entry:
    kind: Kind
    value: str = ""

    @property
    def is_text(self) -> bool:
        return self.kind is Kind.TEXT

    def label(self) -> str:
        if self.kind is Kind.SYMLINK:
            return f"symlink -> {self.value}"
        return f"{self.kind.value} file"


Snapshot = dict[str, Entry]

SNAPSHOT_SCRIPT = f"""
import hashlib, json, os, stat
root, out = "/work", {{}}

def add(rel, kind, value=""):
    if len(out) >= {MAX_FILES}:
        raise SystemExit("too many files")
    out[rel] = [kind, value]

def read(full):
    try:
        fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return "unreadable", ""
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return "special", ""
        data = os.read(fd, {MAX_FILE_BYTES} + 1)
    finally:
        os.close(fd)
    digest = hashlib.sha256(data).hexdigest()
    if len(data) > {MAX_FILE_BYTES} or b"\\x00" in data:
        return "binary", digest
    try:
        return "text", data.decode("utf-8")
    except UnicodeDecodeError:
        return "binary", digest

for base, dirs, files in os.walk(root, followlinks=False):
    dirs.sort()
    for name in sorted(dirs + files):
        full = os.path.join(base, name)
        rel = os.path.relpath(full, root)
        if os.path.islink(full):
            add(rel, "symlink", os.readlink(full))
        elif name in files:
            add(rel, *read(full))
print(json.dumps(out))
"""


def safe_relpath(path: str) -> str:
    pure = PurePosixPath(path)
    if not path or pure.is_absolute() or ".." in pure.parts or _CONTROL.search(path):
        raise ValueError(f"unsafe workspace path: {path!r}")
    return str(pure)


def _entry(raw: object) -> Entry:
    if not (isinstance(raw, list) and len(raw) == 2 and all(isinstance(x, str) for x in raw)):
        raise ValueError(f"bad snapshot entry: {raw!r}")
    return Entry(kind=Kind(raw[0]), value=raw[1])


def parse_snapshot(raw: str) -> Snapshot:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("snapshot must be an object")
    return {safe_relpath(path): _entry(value) for path, value in data.items()}


def _unified(path: str, before: Entry | None, after: Entry | None) -> str:
    def text(entry: Entry | None) -> list[str]:
        return entry.value.splitlines(keepends=True) if entry and entry.is_text else []

    return "".join(
        difflib.unified_diff(
            text(before),
            text(after),
            fromfile=f"a/{path}" if before is not None else "/dev/null",
            tofile=f"b/{path}" if after is not None else "/dev/null",
        )
    )


def _diff_one(path: str, before: Entry | None, after: Entry | None) -> str:
    if before is not None and after is not None and before.kind is after.kind:
        if before.is_text:
            return _unified(path, before, after)
        return f"{before.label()} changed" if before.kind is Kind.BINARY else after.label()
    if all(e is None or e.is_text for e in (before, after)):
        return _unified(path, before, after)
    header = f"{before.label() if before else 'absent'} => {after.label() if after else 'absent'}"
    body = _unified(path, before, after)
    return f"{header}\n{body}" if body else header


def diff_snapshots(before: Snapshot, after: Snapshot) -> list[tuple[str, str]]:
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    return [(p, _diff_one(p, before.get(p), after.get(p))) for p in changed]
