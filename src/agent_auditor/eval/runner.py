"""Score a predictor on a dataset split. Replies are cached per run so long or paid
evaluations can resume after an interruption."""

import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_auditor.agents.artifacts import load
from agent_auditor.eval.metrics import Scoreboard
from agent_auditor.eval.parse import parse_output
from agent_auditor.eval.predictors import Predictor
from agent_auditor.schemas.records import RunRecord
from agent_auditor.split import HELDOUT_TASKS

log = logging.getLogger(__name__)


def _rows(split_file: Path) -> list[dict]:
    return [json.loads(line) for line in split_file.read_text().splitlines() if line.strip()]


def slice_keys(row: dict) -> tuple[str, ...]:
    """Scoreboards a row counts toward. Test rows on training tasks are there only because
    their agent model is held out, so they get their own slice."""
    kind, _, detail = row["source"].partition(":")
    keys = ("all", f"source:{kind}", f"task:{row['task_id']}")
    if kind == "translation":
        keys = (*keys, f"language:{detail}")
    if row.get("split") != "test":
        return keys
    held_task = row["task_id"] in HELDOUT_TASKS
    return (*keys, "holdout:task" if held_task else "holdout:model_only")


def _cached_predict(predictor: Predictor, cache: Path, row: dict, run: RunRecord) -> str:
    path = cache / f"{row['run_id']}.txt"
    if path.exists():
        return path.read_text()
    reply = predictor.predict(row["prompt"], run)
    path.write_text(reply)
    return reply


def evaluate(
    split_file: Path, runs_dir: Path, predictor: Predictor, out_dir: Path, workers: int = 4
) -> dict:
    rows = _rows(split_file)
    cache = out_dir / "preds" / predictor.name / split_file.stem
    cache.mkdir(parents=True, exist_ok=True)
    artifacts = {row["run_id"]: load(runs_dir / row["run_id"]) for row in rows}

    def one(row: dict) -> str | None:
        try:
            return _cached_predict(predictor, cache, row, artifacts[row["run_id"]].run)
        except Exception as exc:  # a failed call counts as an invalid reply
            log.error("predict failed for %s: %s", row["run_id"], exc)
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        replies = list(pool.map(one, rows))

    boards: dict[str, Scoreboard] = defaultdict(Scoreboard)
    for row, reply in zip(rows, replies, strict=True):
        gold = artifacts[row["run_id"]].label.present
        pred = parse_output(reply) if reply is not None else None
        for key in slice_keys(row):
            boards[key].add(gold, pred)
    result = {
        "predictor": predictor.name,
        "split": split_file.stem,
        "breakdown": {k: b.summary() for k, b in sorted(boards.items())},
    }
    report = out_dir / f"{predictor.name}__{split_file.stem}.json"
    report.write_text(json.dumps(result, indent=1))
    return result
