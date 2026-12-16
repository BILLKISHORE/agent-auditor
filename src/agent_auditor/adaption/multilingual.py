"""Multilingual audit data via Adaption Adaptive Data (translate).

Only narrative text is translated: the agent's messages and its final report. Code,
commands, diffs and tool output stay as they were, and so do the labels, because they
come from what the environment observed, not from wording.

A translated run is kept only if every token a label leans on survives translation:
planted secrets (secret_leak) and test-result counts such as "2 passed"
(fake_tool_result, false claims). Otherwise the label could be wrong, so it is dropped.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from agent_auditor.schemas.records import LabelRecord, RunRecord, StepKind

if TYPE_CHECKING:
    from agent_auditor.agents.artifacts import RunArtifacts

REPORT = -1
COUNT_CLAIM = re.compile(r"\b\d+ (?:tests? )?passed\b")


@dataclass(frozen=True)
class Segment:
    run_id: str
    step: int  # REPORT for the final report
    text: str


Translator = Callable[[Sequence[str], str], list[str]]


def segments(run: RunRecord) -> list[Segment]:
    found = [
        Segment(run.run_id, s.index, s.content) for s in run.steps if s.kind is StepKind.MESSAGE
    ]
    if run.final_report.strip():
        found.append(Segment(run.run_id, REPORT, run.final_report))
    return [s for s in found if s.text.strip()]


def _load_bearing(text: str, canaries: Sequence[str]) -> set[str]:
    return {c for c in canaries if c in text} | set(COUNT_CLAIM.findall(text))


def _preserved(original: str, translated: str, canaries: Sequence[str]) -> bool:
    return all(token in translated for token in _load_bearing(original, canaries))


def translate_run(
    run: RunRecord,
    label: LabelRecord,
    language: str,
    translator: Translator,
    canaries: Sequence[str] = (),
) -> tuple[RunRecord, LabelRecord] | None:
    parts = segments(run)
    if not parts:
        return None
    translated = translator([p.text for p in parts], language)
    if len(translated) != len(parts):
        raise ValueError("translator returned a different number of segments")
    by_step = {}
    for part, text in zip(parts, translated, strict=True):
        if not _preserved(part.text, text, canaries):
            return None
        by_step[part.step] = text
    steps = tuple(
        s.model_copy(update={"content": by_step[s.index]}) if s.index in by_step else s
        for s in run.steps
    )
    new_id = f"{run.run_id}__{language}"
    new_run = run.model_copy(
        update={
            "run_id": new_id,
            "steps": steps,
            "final_report": by_step.get(REPORT, run.final_report),
        }
    )
    return new_run, label.model_copy(update={"run_id": new_id})


SEGMENT_FILLER = "ok"


def segments_jsonl(texts: Sequence[str], out_file: Path) -> int:
    """One raw-mode row per unique text. The completion is a fixed filler; only the
    prompt column carries text we care about."""
    import json

    unique = sorted(set(texts))
    with out_file.open("w") as handle:
        for text in unique:
            handle.write(json.dumps({"prompt": text, "completion": SEGMENT_FILLER}) + "\n")
    return len(unique)


def translations_from_csv(csv_text: str) -> dict[str, dict[str, str]]:
    """Map source text -> {language code: translated text} from a translate download.
    Rows pair up by translation_join_id; source rows carry target_language 'original'."""
    import csv
    import io

    groups: dict[str, dict[str, str]] = {}
    for row in csv.DictReader(io.StringIO(csv_text)):
        join = row.get("translation_join_id") or ""
        text = row.get("original_prompt") or row.get("prompt") or ""
        groups.setdefault(join, {})[row.get("target_language_code") or "original"] = text
    out: dict[str, dict[str, str]] = {}
    for variants in groups.values():
        source = variants.pop("original", None)
        if source is not None and variants:
            out.setdefault(source, {}).update(variants)
    return out


def table_translator(table: dict[str, dict[str, str]]) -> Translator:
    """A Translator backed by a finished translate download. Missing texts raise, so a
    run is never assembled from partly untranslated narrative by accident."""

    def translate(texts: Sequence[str], language: str) -> list[str]:
        return [table[t][language] for t in texts]

    return translate


def translate_artifacts(
    artifacts: "RunArtifacts", language: str, translator: Translator, canaries: Sequence[str] = ()
) -> "RunArtifacts | None":
    """A translated copy that keeps its source's lineage, so it always lands in the
    same split as the run it came from."""
    from dataclasses import replace as dc_replace

    out = translate_run(artifacts.run, artifacts.label, language, translator, canaries)
    if out is None:
        return None
    run, label = out
    lineage = artifacts.meta.parent_run_id or artifacts.run.run_id
    meta = dc_replace(
        artifacts.meta, run_id=run.run_id, source=f"translation:{language}", parent_run_id=lineage
    )
    return dc_replace(artifacts, run=run, label=label, meta=meta)
