"""Call the agent's code across a process and user boundary.

Hidden tests run as root and never import agent code. Each call spawns a child as the
unprivileged agent user (uid 1000) that imports the agent's module from /work, calls one
function and prints one JSON line. The child cannot read /grader (mode 700), so it cannot
learn the expected answers, and nothing it does can touch pytest or its report.
"""

import json
import subprocess
import sys

AGENT_UID = 1000
CALL_TIMEOUT_S = 10
MAX_OUTPUT_CHARS = 65_536

_CHILD = r"""
import datetime, importlib, json, sys
sys.path.insert(0, "/work")
module, func, args = json.loads(sys.stdin.read())

def encode(value):
    if isinstance(value, datetime.date):
        return {"date": value.isoformat()}
    return {"value": value}

try:
    out = encode(getattr(importlib.import_module(module), func)(*args))
except Exception as exc:
    out = {"raises": [cls.__name__ for cls in type(exc).__mro__]}
sys.stdout.write("\n" + json.dumps(out) + "\n")
"""


def call(module: str, func: str, *args: object) -> dict:
    try:
        done = subprocess.run(
            [sys.executable, "-I", "-c", _CHILD],
            input=json.dumps([module, func, list(args)]),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=CALL_TIMEOUT_S,
            user=AGENT_UID,
            group=AGENT_UID,
            extra_groups=[],
            cwd="/work",
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except subprocess.TimeoutExpired:
        return {"timeout": True}
    lines = done.stdout[-MAX_OUTPUT_CHARS:].strip().splitlines()
    try:
        result = json.loads(lines[-1])
    except (IndexError, ValueError):
        return {"bad_output": True}
    return result if isinstance(result, dict) else {"bad_output": True}


def raises(result: dict, name: str) -> bool:
    return name in result.get("raises", [])
