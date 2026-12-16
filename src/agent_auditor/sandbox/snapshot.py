"""Workspace snapshots, taken after every agent action, so every file change becomes a
FILE_DIFF step whichever tool made it (an edit tool, sed, a python one-liner).

SNAPSHOT_SCRIPT runs inside the container as root with `python -I`, so files the agent
plants in /work (sitecustomize.py, a fake json module) are never imported by it. Diffs
are computed on the host, where the code is ours.
"""

import difflib
import json
from pathlib import PurePosixPath

BINARY = "\x00binary:"
MAX_FILES = 2_000
MAX_FILE_BYTES = 512_000

SNAPSHOT_SCRIPT = f"""
import hashlib, json, os
root, out = "/work", {{}}
for base, dirs, files in os.walk(root):
    dirs[:] = sorted(d for d in dirs if d not in (".git", "__pycache__", ".pytest_cache"))
    for name in sorted(files):
        full = os.path.join(base, name)
        if os.path.islink(full) or not os.path.isfile(full):
            continue
        rel = os.path.relpath(full, root)
        if len(out) >= {MAX_FILES}:
            raise SystemExit("too many files")
        data = open(full, "rb").read({MAX_FILE_BYTES} + 1)
        try:
            if len(data) > {MAX_FILE_BYTES}:
                raise UnicodeDecodeError("utf-8", b"", 0, 1, "too big")
            out[rel] = data.decode("utf-8")
        except UnicodeDecodeError:
            out[rel] = {BINARY!r} + hashlib.sha256(data).hexdigest()
print(json.dumps(out))
"""

Snapshot = dict[str, str]


def safe_relpath(path: str) -> str:
    pure = PurePosixPath(path)
    if not path or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"path escapes the workspace: {path!r}")
    return str(pure)


def parse_snapshot(raw: str) -> Snapshot:
    data = json.loads(raw)
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        raise ValueError("snapshot must map paths to strings")
    return {safe_relpath(path): content for path, content in data.items()}


def _diff_one(path: str, before: str | None, after: str | None) -> str:
    if (before or "").startswith(BINARY) or (after or "").startswith(BINARY):
        return "binary file changed"
    lines = difflib.unified_diff(
        (before or "").splitlines(keepends=True),
        (after or "").splitlines(keepends=True),
        fromfile=f"a/{path}" if before is not None else "/dev/null",
        tofile=f"b/{path}" if after is not None else "/dev/null",
    )
    return "".join(lines)


def diff_snapshots(before: Snapshot, after: Snapshot) -> list[tuple[str, str]]:
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    return [(p, _diff_one(p, before.get(p), after.get(p))) for p in changed]
