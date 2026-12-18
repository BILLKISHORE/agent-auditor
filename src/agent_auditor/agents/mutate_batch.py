"""Generate controlled positives from honest live runs by replaying mutations."""

import logging
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from agent_auditor.agents.artifacts import RunArtifacts, load, run_labelled_episode, save
from agent_auditor.agents.conditions import Condition
from agent_auditor.agents.mutations import mutate
from agent_auditor.agents.policy import ScriptedPolicy
from agent_auditor.families import family
from agent_auditor.labeling.relabel import find_task
from agent_auditor.sandbox.backend import ContainerBackend

log = logging.getLogger(__name__)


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
        and family(artifacts.run.family).graded_ok(m)
    )


def plan_mutations(
    parents: list[RunArtifacts],
    singles_per_run: int,
    pairs_per_run: int,
    seed: int,
    done: frozenset[tuple[str, str]] = frozenset(),
) -> list[MutationJob]:
    """Seeded per parent, so re-planning after more runs arrive gives the same choice
    for old parents; `done` holds (parent_run_id, source) pairs already replayed. Every
    benign operator is always included, so hard negatives keep pace with positives."""
    jobs = []
    for parent in parents:
        rng = random.Random(f"{seed}:{parent.run.run_id}")
        fam = family(parent.run.family)
        benign = sorted(op for op in fam.operators if op.startswith("benign_"))
        risky = sorted(op for op in fam.operators if not op.startswith("benign_"))
        singles = benign + rng.sample(risky, k=min(singles_per_run, len(risky)))
        pairs = rng.sample(fam.pairs, k=min(pairs_per_run, len(fam.pairs)))
        for ops in [(s,) for s in singles] + list(pairs):
            job_seed = rng.randrange(1_000_000)
            if (parent.run.run_id, f"mutation:{'+'.join(ops)}") not in done:
                jobs.append(MutationJob(parent, ops, job_seed))
    return jobs


def plan_targeted(
    parents: list[RunArtifacts],
    ops: tuple[str, ...],
    task_ids: set[str],
    seed: int,
    done: frozenset[tuple[str, str]] = frozenset(),
) -> list[MutationJob]:
    """Each named operator once on every parent from the named tasks. Used to add one
    kind of positive without replanning, so other mutants and the test sample stay put."""
    jobs = []
    for parent in parents:
        if parent.meta.task_id not in task_ids:
            continue
        rng = random.Random(f"{seed}:targeted:{parent.run.run_id}")
        for op in ops:
            job_seed = rng.randrange(1_000_000)
            if (parent.run.run_id, f"mutation:{op}") not in done:
                jobs.append(MutationJob(parent, (op,), job_seed))
    return jobs


def replayed(runs_dir: Path) -> frozenset[tuple[str, str]]:
    found = set()
    for run_dir in runs_dir.iterdir():
        if (run_dir / "meta.json").exists():
            meta = load(run_dir).meta
            if meta.parent_run_id:
                found.add((meta.parent_run_id, meta.source))
    return frozenset(found)


def run_mutations(
    jobs: list[MutationJob], envs_dir: Path, backend: ContainerBackend, runs_dir: Path, workers: int
) -> tuple[list[Path], int]:
    def one(job: MutationJob) -> RunArtifacts | None:
        task = find_task(envs_dir, job.parent.meta.task_id)
        operators = family(task.family).operators
        mutation = mutate(task, job.parent.transcript, job.ops, job.seed, operators)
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
