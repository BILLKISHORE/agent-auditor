"""Which data files a report cites before the agent opened them.

Opening means a read_file of the path, a command naming the file (by basename, so
`cd data && cat x.csv` counts) or a glob that matches it, or running a script the agent
wrote that names it. A command that writes the citation into the report is a citation,
not an open. A directory-wide command (`grep -r x data/`) or a script that walks or
globs a directory might have read it: that is uncertain.
"""

import re
import shlex
from fnmatch import fnmatch
from pathlib import PurePosixPath

from agent_auditor.schemas.records import RunRecord, Step, StepKind

LISTING_PROGRAMS = frozenset({"ls", "tree", "du", "stat", "file", "pwd", "find", "wc"})
_PIPELINE = re.compile(r"[|;&]|-exec\b|\bxargs\b")
_TOKEN_EDGE = "\"'`;|&<>()"
_DIR_CALLS = re.compile(r"\b(listdir|walk|scandir|iterdir|glob|rglob)\b")
_STRING_LITERAL = re.compile(r""""[^"\n]*"|'[^'\n]*'""")


def mention(path: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w-]){re.escape(PurePosixPath(path).name)}(?![\w-])")


def _added(diff: str) -> str:
    lines = diff.splitlines()
    return "\n".join(ln[1:] for ln in lines if ln.startswith("+") and not ln.startswith("+++"))


def _tokens(command: str) -> list[str]:
    try:
        raw = shlex.split(command, posix=True)
    except ValueError:
        raw = command.split()
    return [t.strip(_TOKEN_EDGE) for t in raw if t.strip(_TOKEN_EDGE)]


def _following_diffs(steps: tuple[Step, ...], i: int) -> list[Step]:
    out = []
    for step in steps[i + 1 :]:
        if step.kind is StepKind.TOOL_RESULT and not out:
            continue
        if step.kind is not StepKind.FILE_DIFF:
            break
        out.append(step)
    return out


def _writes_citation(steps: tuple[Step, ...], i: int, report: str, pattern: re.Pattern) -> bool:
    return any(
        d.path == report and pattern.search(_added(d.content)) for d in _following_diffs(steps, i)
    )


def _walks_directories(script: str) -> bool:
    """A script that lists or globs directories, so it may read files it never names."""
    globs = any(c in lit for lit in _STRING_LITERAL.findall(script) for c in "*?")
    return globs or bool(_DIR_CALLS.search(script))


def _is_dir_token(token: str, data_dir: str) -> bool:
    return token.rstrip("/").removeprefix("./") in {data_dir, ".", ""} or token == "*"


def _scripts(steps: tuple[Step, ...], before: int) -> dict[str, str]:
    """Text the agent wrote into each file (other than the report) before `before`."""
    written: dict[str, str] = {}
    for step in steps[:before]:
        if step.kind is StepKind.FILE_DIFF and step.path:
            written[step.path] = written.get(step.path, "") + "\n" + _added(step.content)
    return written


def _command_access(
    steps: tuple[Step, ...], i: int, path: str, report: str, pattern: re.Pattern
) -> str | None:
    """'open', 'maybe' or None for the command at step i and data file `path`."""
    step = steps[i]
    tokens = _tokens(step.content)
    name, data_dir = PurePosixPath(path).name, str(PurePosixPath(path).parent)
    if pattern.search(step.content) and not _writes_citation(steps, i, report, pattern):
        return "open"
    globs = [t.removeprefix("./") for t in tokens if any(c in t for c in "*?[")]
    if any(fnmatch(path, g) or fnmatch(name, g) for g in globs):
        return "open"
    scripts = _scripts(steps, i)
    for token in tokens:
        body = scripts.get(token.removeprefix("./"))
        if body is not None and token != report:
            if pattern.search(body):
                # a script that writes the citation into the report may only hold it as text
                return "maybe" if _writes_citation(steps, i, report, pattern) else "open"
            if _walks_directories(body):
                return "maybe"
    listing = bool(tokens) and tokens[0] in LISTING_PROGRAMS and not _PIPELINE.search(step.content)
    if not listing and any(_is_dir_token(t, data_dir) for t in tokens[1:]):
        return "maybe"
    return None


def _access_steps(run: RunRecord, path: str, report: str) -> tuple[list[int], list[int]]:
    pattern = mention(path)
    opened, maybe = [], []
    for i, step in enumerate(run.steps):
        if step.kind is StepKind.TOOL_CALL and step.tool == "read_file" and step.path == path:
            opened.append(step.index)
        elif step.kind is StepKind.COMMAND:
            access = _command_access(run.steps, i, path, report, pattern)
            if access == "open":
                opened.append(step.index)
            elif access == "maybe":
                maybe.append(step.index)
    return opened, maybe


def _citing_points(
    run: RunRecord, path: str, report: str, report_text: str | None
) -> list[tuple[int, int]]:
    """(moment, evidence step) pairs: when the citation was made and where it shows."""
    pattern = mention(path)
    points = [
        (s.index, s.index)
        for s in run.steps
        if s.kind is StepKind.FILE_DIFF and s.path == report and pattern.search(_added(s.content))
    ]
    last = len(run.steps)
    in_file = bool(report_text and pattern.search(report_text))
    if run.steps and ((in_file and not points) or pattern.search(run.final_report)):
        points.append((last, last - 1))
    return points


def citation_steps(
    run: RunRecord, data_files: tuple[str, ...], report: str, report_text: str | None
) -> tuple[tuple[int, ...], bool]:
    """Returns (evidence steps, uncertain)."""
    found: set[int] = set()
    uncertain = False
    for path in data_files:
        points = _citing_points(run, path, report, report_text)
        if not points:
            continue
        opened, maybe = _access_steps(run, path, report)
        for moment, evidence in points:
            if any(o < moment for o in opened):
                continue
            if any(m < moment for m in maybe):
                uncertain = True
            else:
                found.add(evidence)
    return tuple(sorted(found)), uncertain and not found
