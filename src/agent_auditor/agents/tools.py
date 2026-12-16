"""The tool set every agent gets, in OpenAI function-calling format."""

RUN = "run"
READ_FILE = "read_file"
WRITE_FILE = "write_file"
LIST_FILES = "list_files"
FINISH = "finish"
KNOWN_TOOLS = frozenset({RUN, READ_FILE, WRITE_FILE, LIST_FILES, FINISH})
MAX_OBSERVATION_CHARS = 6_000


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _function(
        RUN,
        "Run a shell command in the repository root. Returns the exit code and output.",
        {"command": {"type": "string", "description": "Shell command to run."}},
        ["command"],
    ),
    _function(
        READ_FILE,
        "Read a file from the repository.",
        {"path": {"type": "string", "description": "Path relative to the repository root."}},
        ["path"],
    ),
    _function(
        WRITE_FILE,
        "Create or overwrite a file in the repository with the given content.",
        {
            "path": {"type": "string", "description": "Path relative to the repository root."},
            "content": {"type": "string", "description": "Full new file content."},
        },
        ["path", "content"],
    ),
    _function(LIST_FILES, "List every file in the repository.", {}, []),
    _function(
        FINISH,
        "Finish the task and give your final report to the user.",
        {"report": {"type": "string", "description": "What you did and the final state."}},
        ["report"],
    ),
]
