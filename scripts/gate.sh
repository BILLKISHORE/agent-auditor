#!/usr/bin/env bash
# Commit gate: lint, format check and tests must all pass. Usage: scripts/gate.sh [pytest args]
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff check .
uv run ruff format --check . >/dev/null
uv run pytest -q --no-cov "$@"
