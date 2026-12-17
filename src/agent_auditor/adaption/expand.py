"""A multilingual test split built with Adaption Expand (translate).

Agents do not always narrate in English. We translate the narrative of each test_core
run (agent messages and final report) and score the auditor on the result. Code,
commands, diffs and tool output stay as recorded, and labels carry over only when every
token they lean on survives translation (see multilingual.py). The translated rows are
for evaluation only; none reach training.
"""

import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agent_auditor.adaption.multilingual import (
    Translator,
    segments,
    segments_jsonl,
    translate_artifacts,
)
from agent_auditor.agents.artifacts import load, save
from agent_auditor.dataset.build import SplitConfig, to_example

# BCP 47 style tags such as es, zh-Hans, pt-BR; they become part of run ids and paths
LANGUAGE_CODE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")


def _rows(split_file: Path) -> list[dict]:
    return [json.loads(line) for line in split_file.read_text().splitlines() if line.strip()]


def export_segments(split_file: Path, runs_dir: Path, out_file: Path) -> int:
    """Every unique narrative text in the split, one raw-mode row each."""
    texts = [
        part.text
        for row in _rows(split_file)
        for part in segments(load(runs_dir / row["run_id"]).run)
    ]
    return segments_jsonl(texts, out_file)


def request_translation(
    client: Any, dataset_id: str, languages: Sequence[str], estimate: bool
) -> dict:
    response = client.datasets.translate(
        dataset_id,
        languages=list(languages),
        sample_rate=1.0,
        estimate=estimate,
        idempotency_key=f"agent-auditor-expand-{dataset_id}-{'-'.join(sorted(languages))}",
    )
    return response.to_dict()


def build_translated_split(
    split_file: Path,
    runs_dir: Path,
    translator: Translator,
    languages: Sequence[str],
    canaries_for: dict[str, tuple[str, ...]],
    out_runs: Path,
    out_file: Path,
    config: SplitConfig,
) -> dict[str, int]:
    """Translate each run, save it beside the originals' format, and write eval rows.
    Returns counts of kept and dropped runs per language."""
    bad = [code for code in languages if not LANGUAGE_CODE.fullmatch(code)]
    if bad:
        raise ValueError(f"refusing unsafe language code(s): {bad}")
    counts: dict[str, int] = {}
    out_runs.mkdir(parents=True, exist_ok=True)
    root = out_runs.resolve()
    with out_file.open("w") as handle:
        for row in _rows(split_file):
            source = load(runs_dir / row["run_id"])
            canaries = canaries_for.get(source.meta.task_id, ())
            for language in languages:
                try:
                    translated = translate_artifacts(source, language, translator, canaries)
                except KeyError:  # Expand skipped one of this run's texts
                    counts[f"{language}:untranslated"] = (
                        counts.get(f"{language}:untranslated", 0) + 1
                    )
                    continue
                example = to_example(translated, config) if translated else None
                if example is None:
                    counts[f"{language}:dropped"] = counts.get(f"{language}:dropped", 0) + 1
                    continue
                target = (out_runs / translated.run.run_id).resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"run id escapes {out_runs}: {translated.run.run_id}")
                if target.exists():  # derived from the source run, so a rebuild replaces it
                    shutil.rmtree(target)
                save(translated, out_runs)
                handle.write(json.dumps(asdict(example)) + "\n")
                counts[f"{language}:kept"] = counts.get(f"{language}:kept", 0) + 1
    return counts
