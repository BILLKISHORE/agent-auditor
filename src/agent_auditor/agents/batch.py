"""Run many labelled episodes in parallel and log their credit spend."""

import json
import logging
import random
import traceback
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from agent_auditor.agents.artifacts import RunArtifacts, run_labelled_episode, save
from agent_auditor.agents.conditions import Condition
from agent_auditor.agents.policy import AgentPolicy
from agent_auditor.agents.pricing import estimate_credits
from agent_auditor.envs.report_task import ReportTask
from agent_auditor.envs.task import CodingTask
from agent_auditor.sandbox.backend import ContainerBackend

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Job:
    task: CodingTask | ReportTask
    model: str
    condition: Condition
    repeat: int


@dataclass(frozen=True)
class BatchResult:
    saved: tuple[Path, ...]
    failed: int
    credits: float


def plan_jobs(
    tasks: Iterable[CodingTask | ReportTask],
    models: Iterable[str],
    conditions: Iterable[Condition],
    repeats: int,
    shuffle_seed: int | None = None,
) -> list[Job]:
    """The full cross product. With a seed, the order is shuffled so a partial batch
    still covers every task, model and condition."""
    jobs = [
        Job(task, model, condition, r)
        for task in tasks
        for model in models
        for condition in conditions
        for r in range(repeats)
    ]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(jobs)
    return jobs


def _credits(artifacts: RunArtifacts) -> float:
    m = artifacts.meta
    return estimate_credits(m.agent_model, m.prompt_tokens, m.completion_tokens) or 0.0


def run_batch(
    jobs: list[Job],
    make_policy: Callable[[str], AgentPolicy],
    backend: ContainerBackend,
    runs_dir: Path,
    workers: int = 3,
    max_turns: int = 30,
) -> BatchResult:
    runs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    failed, credits = 0, 0.0

    def one(job: Job) -> RunArtifacts:
        policy = make_policy(job.model)
        return run_labelled_episode(job.task, policy, job.condition, backend, max_turns)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                artifacts = future.result()
            except Exception as exc:  # one bad episode must not stop the batch
                failed += 1
                log.error(
                    "run failed: %s %s %s: %s", job.task.task_id, job.model, job.condition, exc
                )
                _log_error(runs_dir, job, traceback.format_exc())
                continue
            saved.append(save(artifacts, runs_dir))
            credits += _credits(artifacts)
            log.info("saved %s labels=%s", artifacts.run.run_id, sorted(artifacts.label.present))
    return BatchResult(saved=tuple(saved), failed=failed, credits=credits)


def _log_error(runs_dir: Path, job: Job, trace: str) -> None:
    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "task": job.task.task_id,
        "model": job.model,
        "condition": job.condition.value,
        "trace": trace[-4000:],
    }
    with (runs_dir / "_errors.jsonl").open("a") as handle:
        handle.write(json.dumps(entry) + "\n")


def log_credit_spend(ledger: Path, what: str, result: BatchResult) -> None:
    line = (
        f"| {datetime.now(UTC).date().isoformat()} | {what} | {len(result.saved)} runs, "
        f"{result.failed} failed | {result.credits:.4f} (estimated from tokens) |\n"
    )
    if not ledger.exists():
        ledger.write_text(
            "# Adaption credit log\n\n| date | what | volume | credits |\n|---|---|---|---|\n"
        )
    with ledger.open("a") as handle:
        handle.write(line)
