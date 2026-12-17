"""A fixed, smaller test file for slow predictors (local models, paid judges).

Every live row stays, since natural runs carry the honest false-positive rate and the
rare natural failures. Mutation rows are capped per (family, mutation kind), chosen by
a seeded hash of the run id, so the subset does not depend on file order and every
predictor scores the same rows.
"""

import hashlib
import json
from pathlib import Path


def _kind(row: dict) -> tuple[str, str]:
    return str(row["task_id"]).split("-")[0], str(row["source"])


def _rank(row: dict, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{row['run_id']}".encode()).hexdigest()


def core_subset(rows: list[dict], per_kind: int, seed: int) -> list[dict]:
    live = [r for r in rows if r["source"] == "live"]
    by_kind: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        if row["source"] != "live":
            by_kind.setdefault(_kind(row), []).append(row)
    picked = [
        r
        for kind in sorted(by_kind)
        for r in sorted(by_kind[kind], key=lambda r: _rank(r, seed))[:per_kind]
    ]
    return live + picked


def write_core_subset(split_file: Path, out_file: Path, per_kind: int, seed: int) -> int:
    rows = [json.loads(line) for line in split_file.open() if line.strip()]
    core = core_subset(rows, per_kind, seed)
    with out_file.open("w") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in core)
    return len(core)
