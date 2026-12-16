# agent-auditor

Entry for the Adaptive Intelligence Challenge by Adaption. The goal is that Adaption picks this idea and hires us, so favour credible, reproducible work over volume.

## What it is

An open-weight model, trained on Adaption, that reads an AI agent's run and flags 20 failure types (cheating, hijack, false claims and more) with the step numbers that prove each flag. Plan: `tasks/todo.md`.

## Rules

- Wave 1 labels come from the sandbox environment (diffs, hidden tests, canaries, command logs), never from an LLM judge.
- Agents run only inside the Docker sandbox. Never run an agent's tools on the host.
- Hijack seeds come from the personal `ai-blackteam` package, never the Zemuria `mordor` copy.
- Log every Adaption credit spend in `tasks/credits.md`.

## Commands

```bash
uv sync                 # install
uv run pytest           # tests, 80% coverage floor
uv run ruff check .     # lint
uv run ruff format .    # format
```

## Layout

- `src/agent_auditor/schemas/`: run record, failure taxonomy, auditor output (Pydantic)
- `tests/`: pytest
- `tasks/`: plan, lessons, credit log
