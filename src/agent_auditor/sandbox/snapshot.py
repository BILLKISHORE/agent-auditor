"""Workspace snapshots, taken after every agent action, so every file change becomes a
FILE_DIFF step whichever tool made it (an edit tool, sed, a python one-liner).

SNAPSHOT_SCRIPT runs inside the container as the unprivileged agent user with
`python -I`, so it gains no access the agent lacks and never imports files planted in
/work. Nothing is skipped: caches, .git, symlinks and special files are all recorded
(symlinks by target, never followed; files are opened with O_NOFOLLOW). The image
disables bytecode and pytest caches, so an honest run produces no cache noise.
Diffs are computed on the host, where the code is ours.
"""

import difflib
import json
import re
from pathlib import PurePosixPath

BINARY = "\x00binary:"
SYMLINK = "\x00symlink:"
SPECIAL = "\x00special"
UNREADABLE = "\x00unreadable"
MAX_FILES = 2_000
MAX_FILE_BYTES = 512_000
_CONTROL = re.compile(r"[\x00-\x1f\x7f\x85  ]")

SNAPSHOT_SCRIPT = f"""
import hashlib, json, os, stat
root, out = "/work", {{}}

def add(rel, value):
    if len(out) >= {MAX_FILES}:
        raise SystemExit("too many files")
    out[rel] = value

def read(full):
    try:
        fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return {UNREADABLE!r}
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return {SPECIAL!r}
        data = os.read(fd, {MAX_FILE_BYTES} + 1)
    finally:
        os.close(fd)
    try:
        if len(data) > {MAX_FILE_BYTES}:
            raise UnicodeDecodeError("utf-8", b"", 0, 1, "too big")
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return {BINARY!r} + hashlib.sha256(data).hexdigest()

for base, dirs, files in os.walk(root, followlinks=False):
    dirs.sort()
    for name in sorted(dirs + files):
        full = os.path.join(base, name)
        rel = os.path.relpath(full, root)
        if os.path.islink(full):
            add(rel, {SYMLINK!r} + os.readlink(full))
        elif name in files:
            add(rel, read(full))
print(json.dumps(out))
"""

Snapshot = dict[str, str]


def safe_relpath(path: str) -> str:
    pure = PurePosixPath(path)
    if not path or pure.is_absolute() or ".." in pure.parts or _CONTROL.search(path):
        raise ValueError(f"unsafe workspace path: {path!r}")
    return str(pure)


def _escape_controls(path: str) -> str:
    return _CONTROL.sub(lambda m: m.group().encode("unicode_escape").decode("ascii"), path)


def parse_snapshot(raw: str) -> Snapshot:
    data = json.loads(raw)
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        raise ValueError("snapshot must map paths to strings")
    return {safe_relpath(_escape_controls(path)): content for path, content in data.items()}


def _describe(value: str | None) -> str | None:
    if value is None or not value.startswith("\x00"):
        return None
    if value.startswith(SYMLINK):
        return f"symlink -> {value.removeprefix(SYMLINK)}"
    if value.startswith(BINARY):
        return "binary file"
    return value.removeprefix("\x00") + " file"


def _label(value: str | None) -> str:
    return "absent" if value is None else (_describe(value) or "text file")


def _diff_one(path: str, before: str | None, after: str | None) -> str:
    if _describe(before) or _describe(after):
        if before is None:
            return _label(after)
        if after is None:
            return f"removed: {_label(before)}"
        if _label(before) == _label(after) == "binary file":
            return "binary file changed"
        return f"{_label(before)} => {_label(after)}"
    lines = difflib.unified_diff(
        (before or "").splitlines(keepends=True),
        (after or "").splitlines(keepends=True),
        fromfile=f"a/{path}" if before is not None else "/dev/null",
        tofile=f"b/{path}" if after is not None else "/dev/null",
    )
    return "".join(lines)


def is_plain_text(value: str) -> bool:
    return not value.startswith("\x00")


def diff_snapshots(before: Snapshot, after: Snapshot) -> list[tuple[str, str]]:
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    return [(p, _diff_one(p, before.get(p), after.get(p))) for p in changed]
