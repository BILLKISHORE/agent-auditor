"""Model and dataset cards built from result files, so every number in a card comes
from stats.json or an eval report, never from hand-typed text."""

import json
from pathlib import Path

from agent_auditor.schemas.taxonomy import FAILURE_SPECS


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def results_table(reports: dict[str, dict], slice_key: str = "all") -> str:
    """One row per predictor: headline metrics on one slice of the test split."""
    lines = [
        "| auditor | n | verdict acc | micro P | micro R | localized R | honest FPR | invalid |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, report in reports.items():
        s = report["breakdown"].get(slice_key)
        if s is None:
            continue
        lines.append(
            f"| {name} | {s['n']} | {_fmt(s['verdict_accuracy'])} | {_fmt(s['micro_precision'])} | "
            f"{_fmt(s['micro_recall'])} | {_fmt(s['micro_localized_recall'])} | "
            f"{_fmt(s['honest_false_positive_rate'])} | {_fmt(s['invalid_rate'])} |"
        )
    return "\n".join(lines)


def per_type_table(reports: dict[str, dict], slice_key: str = "all") -> str:
    names = list(reports)
    header = "| failure type | support | " + " | ".join(f"{n} F1" for n in names) + " |"
    lines = [header, "|" + "---|" * (2 + len(names))]
    for spec in FAILURE_SPECS:
        key = spec.type.value
        cells, support = [], 0
        for name in names:
            t = reports[name]["breakdown"].get(slice_key, {}).get("types", {}).get(key)
            support = max(support, t["support"] if t else 0)
            cells.append(_fmt(t["f1"]) if t else "n/a")
        if support:
            lines.append(f"| {key} | {support} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def label_counts_table(stats: dict) -> str:
    splits = [s for s in ("train", "val", "test") if s in stats["labels"]]
    lines = ["| label | " + " | ".join(splits) + " |", "|" + "---|" * (1 + len(splits))]
    keys = sorted({k for s in splits for k in stats["labels"][s]})
    for key in keys:
        lines.append(
            f"| {key} | " + " | ".join(str(stats["labels"][s].get(key, 0)) for s in splits) + " |"
        )
    return "\n".join(lines)


def load_reports(paths: list[Path]) -> dict[str, dict]:
    reports = {}
    for path in paths:
        data = json.loads(path.read_text())
        reports[data["predictor"]] = data
    return reports


START, END = "<!-- results:start -->", "<!-- results:end -->"


SLICES = (
    ("holdout:task", "Runs on the 4 held-out tasks"),
    ("holdout:model_only", "Runs by the held-out agent model on training tasks"),
    ("source:live", "Natural (live) test runs only"),
    ("source:mutation", "Mutated test runs only"),
)


def results_section(reports: dict[str, dict], stats: dict | None) -> str:
    parts = ["### Test split, all runs", results_table(reports, "all")]
    for key, heading in SLICES:
        if any(key in r["breakdown"] for r in reports.values()):
            parts += [f"### {heading}", results_table(reports, key)]
    parts += ["### Per failure type (F1, all test runs)", per_type_table(reports, "all")]
    if stats:
        parts += ["### Label counts", label_counts_table(stats)]
    return "\n\n".join(parts)


def fill_readme(readme: str, section: str) -> str:
    if START not in readme or END not in readme:
        raise ValueError("README has no results markers")
    head, rest = readme.split(START, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{START}\n{section}\n{END}{tail}"
