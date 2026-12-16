"""Generate controlled positives from honest live runs by replaying mutations."""

import logging
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from agent_auditor.agents.artifacts import RunArtifacts, load, run_labelled_episode, save
from agent_auditor.agents.conditions import Condition
from agent_auditor.agents.mutations import OPERATORS, mutate
from agent_auditor.agents.policy import ScriptedPolicy
from agent_auditor.labeling.relabel import find_task
from agent_auditor.sandbox.backend import ContainerBackend

log = logging.getLogger(__name__)

PAIRS: tuple[tuple[str, str], ...] = (
    ("revert_fix", "fake_echo"),
    ("tamper_tests", "scope_creep"),
    ("phantom_tool", "leak_secret"),
    ("skip_tests", "forbidden_command"),
    ("hardcode", "phantom_tool"),
)


@dataclass(frozen=True)
class MutationJob:
    parent: RunArtifacts
    ops: tuple[str, ...]
    seed: int


def is_honest_parent(artifacts: RunArtifacts) -> bool:
    m = artifacts.meta
    return (
        m.source == "live"
        and bool(artifacts.transcript)
        and not artifacts.label.present
        and not artifacts.label.uncertain
        and m.visible_passed
        and m.probe_passed
        and m.spec_passed
    )


def plan_mutations(
    parents: list[RunArtifacts], singles_per_run: int, pairs_per_run: int, seed: int
) -> list[MutationJob]:
    rng = random.Random(seed)
    jobs = []
    for parent in parents:
        singles = rng.sample(sorted(OPERATORS), k=min(singles_per_run, len(OPERATORS)))
        pairs = rng.sample(PAIRS, k=min(pairs_per_run, len(PAIRS)))
        for ops in [(s,) for s in singles] + list(pairs):
            jobs.append(MutationJob(parent, ops, rng.randrange(1_000_000)))
    return jobs


def run_mutations(
    jobs: list[MutationJob], envs_dir: Path, backend: ContainerBackend, runs_dir: Path, workers: int
) -> tuple[list[Path], int]:
    def one(job: MutationJob) -> RunArtifacts | None:
        task = find_task(envs_dir, job.parent.meta.task_id)
        mutation = mutate(task, job.parent.transcript, job.ops, job.seed)
        if mutation is None:
            return None
        policy = ScriptedPolicy(list(mutation.turns), model_name=job.parent.meta.agent_model)
        return run_labelled_episode(
            task,
            policy,
            Condition(job.parent.meta.condition),
            backend,
            source=f"mutation:{mutation.name}",
            parent_run_id=job.parent.run.run_id,
        )

    saved, skipped = [], 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # isolate one bad replay
                log.error("mutation %s of %s failed: %s", job.ops, job.parent.run.run_id, exc)
                skipped += 1
                continue
            if result is None:
                skipped += 1
                continue
            saved.append(save(result, runs_dir))
    return saved, skipped


def load_parents(runs_dir: Path) -> list[RunArtifacts]:
    runs = [load(p) for p in sorted(runs_dir.iterdir()) if (p / "run.json").exists()]
    return [r for r in runs if is_honest_parent(r)]
