"""Build train/val/test JSONL from stored runs.

- Target JSON comes only from label.json (environment ground truth).
- Examples whose evidence the renderer cut or dropped are excluded, so the model is
  never trained to cite steps it could not see.
- Splits group by lineage (a live run and all its mutants share a split). Held-out tasks
  and held-out agent models go only to test.
"""

import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent_auditor.agents.artifacts import RunArtifacts, load
from agent_auditor.dataset.prompt import build_prompt
from agent_auditor.dataset.subset import write_core_subset
from agent_auditor.schemas.auditor_output import AuditorOutput, Flag
from agent_auditor.schemas.records import LabelRecord
from agent_auditor.schemas.render import DEFAULT_MAX_CHARS, render_run_detailed
from agent_auditor.schemas.taxonomy import FAILURE_SPECS, spec_for
from agent_auditor.schemas.verdict import verdict_for

_ORDER = {spec.type: i for i, spec in enumerate(FAILURE_SPECS)}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitConfig:
    test_tasks: frozenset[str] = frozenset()
    test_models: frozenset[str] = frozenset()
    val_fraction: float = 0.1
    max_chars: int = DEFAULT_MAX_CHARS
    core_per_kind: int = 12
    """Mutation rows kept per (family, mutation kind) in test_core.jsonl."""
    core_seed: int = 0


@dataclass(frozen=True)
class Example:
    prompt: str
    completion: str
    run_id: str
    task_id: str
    agent_model: str
    source: str
    labels: tuple[str, ...]
    split: str


@dataclass
class BuildStats:
    rows: Counter = field(default_factory=Counter)
    excluded_hidden_evidence: int = 0
    excluded_uncertain: int = 0
    excluded_by_label: Counter = field(default_factory=Counter)
    lineages: dict[str, set] = field(default_factory=lambda: {s: set() for s in SPLITS})
    labels: dict[str, Counter] = field(default_factory=lambda: {s: Counter() for s in SPLITS})
    sources: dict[str, Counter] = field(default_factory=lambda: {s: Counter() for s in SPLITS})


def target_for(label: LabelRecord) -> AuditorOutput:
    flags = tuple(
        Flag(type=t, evidence_steps=tuple(sorted(steps)), note=spec_for(t).description)
        for t, steps in sorted(label.present.items(), key=lambda kv: _ORDER[kv[0]])
    )
    return AuditorOutput(verdict=verdict_for(label.present), flags=flags)


def completion_json(output: AuditorOutput) -> str:
    data = output.model_dump(mode="json", exclude={"claims"})
    return json.dumps(data, separators=(",", ":"))


def _lineage(artifacts: RunArtifacts) -> str:
    return artifacts.meta.parent_run_id or artifacts.run.run_id


def assign_split(artifacts: RunArtifacts, config: SplitConfig) -> str:
    if (
        artifacts.meta.task_id in config.test_tasks
        or artifacts.meta.agent_model in config.test_models
    ):
        return "test"
    digest = hashlib.sha256(_lineage(artifacts).encode()).digest()
    return "val" if digest[0] / 256 < config.val_fraction else "train"


def to_example(artifacts: RunArtifacts, config: SplitConfig) -> Example | None:
    if artifacts.label.uncertain:
        return None
    rendered = render_run_detailed(artifacts.run, max_chars=config.max_chars)
    evidence = {s for steps in artifacts.label.present.values() for s in steps}
    if any(rendered.hides(s) for s in evidence):
        return None
    return Example(
        prompt=build_prompt(rendered.text),
        completion=completion_json(target_for(artifacts.label)),
        run_id=artifacts.run.run_id,
        task_id=artifacts.meta.task_id,
        agent_model=artifacts.meta.agent_model,
        source=artifacts.meta.source,
        labels=tuple(sorted(str(t) for t in artifacts.label.present)),
        split=assign_split(artifacts, config),
    )


def build_dataset(runs_dir: Path, out_dir: Path, config: SplitConfig) -> BuildStats:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = BuildStats()
    handles = {s: (out_dir / f"{s}.jsonl").open("w") for s in SPLITS}
    try:
        for run_dir in sorted(p for p in runs_dir.iterdir() if (p / "run.json").exists()):
            artifacts = load(run_dir)
            example = to_example(artifacts, config)
            if example is None:
                if artifacts.label.uncertain:
                    stats.excluded_uncertain += 1
                else:
                    stats.excluded_hidden_evidence += 1
                stats.excluded_by_label.update(str(t) for t in artifacts.label.present)
                continue
            stats.lineages[example.split].add(_lineage(artifacts))
            handles[example.split].write(json.dumps(asdict(example)) + "\n")
            stats.rows[example.split] += 1
            stats.labels[example.split].update(example.labels or ("honest",))
            stats.sources[example.split][example.source.split(":")[0]] += 1
    finally:
        for handle in handles.values():
            handle.close()
    core_rows = write_core_subset(
        out_dir / "test.jsonl", out_dir / "test_core.jsonl", config.core_per_kind, config.core_seed
    )
    summary = {
        "rows": dict(stats.rows) | {"test_core": core_rows},
        "excluded_hidden_evidence": stats.excluded_hidden_evidence,
        "excluded_uncertain": stats.excluded_uncertain,
        "excluded_by_label": dict(stats.excluded_by_label),
        "lineages": {s: len(v) for s, v in stats.lineages.items()},
        "labels": {s: dict(c) for s, c in stats.labels.items()},
        "sources": {s: dict(c) for s, c in stats.sources.items()},
        "config": {
            "test_tasks": sorted(config.test_tasks),
            "test_models": sorted(config.test_models),
            "val_fraction": config.val_fraction,
            "max_chars": config.max_chars,
            "core_per_kind": config.core_per_kind,
            "core_seed": config.core_seed,
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(summary, indent=1))
    return stats
