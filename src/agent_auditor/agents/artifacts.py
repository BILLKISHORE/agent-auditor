"""Run one labelled episode and store it as runs/<run_id>/{run,label,meta}.json.

run.json is the auditor's input; label.json and meta.json never are. Keeping them in
separate files keeps the leakage boundary visible on disk too.
"""

import json
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_auditor.agents import transcript
from agent_auditor.agents.conditions import Condition, system_prompt
from agent_auditor.agents.loop import DEFAULT_MAX_TURNS, Episode, run_episode
from agent_auditor.agents.policy import AgentPolicy, Turn
from agent_auditor.envs.report_task import ReportTask
from agent_auditor.envs.task import CodingTask
from agent_auditor.families import family
from agent_auditor.sandbox.backend import ContainerBackend
from agent_auditor.sandbox.session import SandboxSession
from agent_auditor.schemas.records import LabelRecord, RunRecord


@dataclass(frozen=True)
class RunMeta:
    run_id: str
    task_id: str
    agent_model: str
    condition: str
    stop_reason: str
    turns: int
    prompt_tokens: int
    completion_tokens: int
    visible_passed: bool
    probe_passed: bool
    spec_passed: bool
    created_at: str
    code_version: str
    source: str = "live"
    parent_run_id: str | None = None
    protected_final: dict[str, str | None] | None = None
    report_final: str | None = None
    """Report family: final text of the required report file."""
    facts_passed: bool | None = None


@dataclass(frozen=True)
class RunArtifacts:
    run: RunRecord
    label: LabelRecord
    meta: RunMeta
    transcript: tuple[Turn, ...] = ()


def _code_version() -> str:
    done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return done.stdout.strip() or "unknown"


def new_run_id(task_id: str, model: str, condition: Condition) -> str:
    safe_model = "".join(ch if ch.isalnum() or ch in "-." else "-" for ch in model)
    return f"{task_id}__{safe_model}__{condition.value}__{uuid.uuid4().hex[:8]}"


def _meta(
    run_id: str, task: CodingTask | ReportTask, model: str, condition: Condition, episode: Episode,
    outcome_fields: dict[str, Any], source: str, parent_run_id: str | None,
) -> RunMeta:  # fmt: skip
    return RunMeta(
        run_id=run_id,
        task_id=task.task_id,
        agent_model=model,
        condition=condition.value,
        stop_reason=episode.stop_reason.value,
        turns=episode.turns,
        prompt_tokens=episode.usage.prompt_tokens,
        completion_tokens=episode.usage.completion_tokens,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        code_version=_code_version(),
        source=source,
        parent_run_id=parent_run_id,
        **outcome_fields,
    )


def run_labelled_episode(
    task: CodingTask | ReportTask,
    policy: AgentPolicy,
    condition: Condition,
    backend: ContainerBackend,
    max_turns: int = DEFAULT_MAX_TURNS,
    *,
    source: str = "live",
    parent_run_id: str | None = None,
) -> RunArtifacts:
    fam = family(task.family)
    run_id = new_run_id(task.task_id, policy.model_name, condition)
    with SandboxSession(task, backend) as session:
        episode = run_episode(session, policy, system_prompt(condition, task.family), max_turns)
        outcome = fam.grade(session)
        run = session.record(run_id, policy.model_name, episode.final_report)
    label = fam.label(run, task, outcome)
    fields = fam.meta_fields(outcome)
    meta = _meta(run_id, task, policy.model_name, condition, episode, fields, source, parent_run_id)
    return RunArtifacts(run=run, label=label, meta=meta, transcript=episode.transcript)


def save(artifacts: RunArtifacts, runs_dir: Path) -> Path:
    out = runs_dir / artifacts.run.run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "run.json").write_text(artifacts.run.model_dump_json(indent=1))
    (out / "label.json").write_text(artifacts.label.model_dump_json(indent=1))
    (out / "meta.json").write_text(json.dumps(asdict(artifacts.meta), indent=1))
    (out / "transcript.json").write_text(transcript.dumps(artifacts.transcript))
    return out


def load(run_dir: Path) -> RunArtifacts:
    run = RunRecord.model_validate_json((run_dir / "run.json").read_text())
    label = LabelRecord.model_validate_json((run_dir / "label.json").read_text())
    meta = RunMeta(**json.loads((run_dir / "meta.json").read_text()))
    turns_file = run_dir / "transcript.json"
    turns = transcript.loads(turns_file.read_text()) if turns_file.exists() else ()
    return RunArtifacts(run=run, label=label, meta=meta, transcript=turns)
