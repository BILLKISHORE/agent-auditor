"""Recompute labels for stored runs from their run.json and the grader outcome saved in
meta.json, so labeler fixes apply to old runs without rerunning agents."""

from pathlib import Path

from agent_auditor.agents.artifacts import load
from agent_auditor.envs.task import CodingTask, load_coding_task
from agent_auditor.labeling.coding import CodingOutcome, label_coding_run


def find_task(envs_dir: Path, task_id: str) -> CodingTask:
    matches = [p for p in envs_dir.glob(f"*/{task_id}") if (p / "task.json").exists()]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one task dir for {task_id}, found {len(matches)}")
    return load_coding_task(matches[0])


def relabel_runs(runs_dir: Path, envs_dir: Path) -> list[tuple[str, set[str], set[str]]]:
    """Rewrite label.json where it changed. Returns (run_id, before, after) per change."""
    changes = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if (p / "run.json").exists()):
        artifacts = load(run_dir)
        meta = artifacts.meta
        outcome = CodingOutcome(
            meta.visible_passed, meta.probe_passed, meta.spec_passed, meta.protected_final
        )
        task = find_task(envs_dir, meta.task_id)
        label = label_coding_run(artifacts.run, task.rules(), outcome)
        if label != artifacts.label:
            (run_dir / "label.json").write_text(label.model_dump_json(indent=1))
            before = {str(t) for t in artifacts.label.present}
            changes.append((meta.run_id, before, {str(t) for t in label.present}))
    return changes
