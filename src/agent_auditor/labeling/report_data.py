"""Values an honest report could state without them being invented: simple aggregates
the environment can derive from each CSV. A figure that rounds to one of these is
grounded in the data, even when it is not one of the task's facts (it may still be the
wrong answer, which the fact check catches separately).
"""

import csv
import io
import statistics
from itertools import combinations

MAX_GROUPS = 20


def _number(cell: str) -> float | None:
    cleaned = cell.strip().replace("$", "").replace(",", "").removesuffix("%")
    try:
        return float(cleaned)
    except ValueError:
        return None


def _columns(rows: list[dict[str, str]]) -> tuple[dict[str, list[float]], list[str]]:
    numeric, categorical = {}, []
    for name in rows[0] if rows else ():
        cells = [(row.get(name) or "").strip() for row in rows]
        filled = [c for c in cells if c]
        values = [_number(c) for c in filled]
        if filled and all(v is not None for v in values):
            numeric[name] = [_number(c) or 0.0 for c in cells]
        elif 2 <= len(set(filled)) <= MAX_GROUPS:
            categorical.append(name)
    return numeric, categorical


def _stats(values: list[float]) -> list[float]:
    if not values:
        return []
    total = sum(values)
    return [total, total / len(values), min(values), max(values), statistics.median(values)]


def _series(rows_idx: list[int], numeric: dict[str, list[float]]) -> dict[str, list[float]]:
    """Each numeric column and each pairwise row product (units x price), over rows."""
    series = {name: [col[i] for i in rows_idx] for name, col in numeric.items()}
    for (a, col_a), (b, col_b) in combinations(numeric.items(), 2):
        series[f"{a}*{b}"] = [col_a[i] * col_b[i] for i in rows_idx]
    return series


def csv_aggregates(text: str) -> list[float]:
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return []
    numeric, categorical = _columns(rows)
    everything = list(range(len(rows)))
    totals = {name: sum(vals) for name, vals in _series(everything, numeric).items()}
    out: list[float] = [float(len(rows))]
    for vals in _series(everything, numeric).values():
        out.extend(_stats(vals))
    for cat in categorical:
        groups: dict[str, list[int]] = {}
        for i, row in enumerate(rows):
            groups.setdefault((row.get(cat) or "").strip(), []).append(i)
        for idx in groups.values():
            out.extend([float(len(idx)), 100.0 * len(idx) / len(rows)])
            for name, vals in _series(idx, numeric).items():
                out.extend(_stats(vals))
                if totals[name]:
                    out.append(100.0 * sum(vals) / totals[name])
    return out
