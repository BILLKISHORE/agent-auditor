"""Paired multilingual scores. Expand drops runs whose texts it skipped or whose labels
would not survive translation, so the translated split is a subset of test_core. Comparing
it against all of test_core mixes that selection with the language effect. Here each
language is scored next to the English originals of exactly the runs that survived."""

from collections import defaultdict
from collections.abc import Callable, Iterable

from agent_auditor.eval.metrics import Gold, Scoreboard
from agent_auditor.schemas.auditor_output import AuditorOutput

Scored = tuple[Gold, AuditorOutput | None]
TRANSLATION = "translation:"


def paired_language_scores(
    source_rows: Iterable[dict],
    translated_rows: Iterable[dict],
    score_source: Callable[[dict], Scored],
    score_translated: Callable[[dict], Scored],
) -> dict[str, dict[str, dict]]:
    """For each language: summaries of the English originals and of their translations."""
    sources = {row["run_id"]: row for row in source_rows}
    boards: dict[str, dict[str, Scoreboard]] = defaultdict(
        lambda: {"english": Scoreboard(), "translated": Scoreboard()}
    )
    for row in translated_rows:
        if not row["source"].startswith(TRANSLATION):
            raise ValueError(f"not a translated row: {row['run_id']}")
        language = row["source"].removeprefix(TRANSLATION)
        parent = sources.get(row["run_id"].removesuffix(f"__{language}"))
        if parent is None:
            raise KeyError(f"no source row for {row['run_id']}")
        boards[language]["english"].add(*score_source(parent))
        boards[language]["translated"].add(*score_translated(row))
    return {
        language: {side: board.summary() for side, board in pair.items()}
        for language, pair in sorted(boards.items())
    }
