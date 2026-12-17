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


def _groups(rows: list[dict[str, str]], cols: tuple[str, ...]) -> dict[tuple, list[int]]:
    groups: dict[tuple, list[int]] = {}
    for i, row in enumerate(rows):
        key = tuple((row.get(c) or "").strip() for c in cols)
        groups.setdefault(key, []).append(i)
    return groups


def _group_values(
    idx: list[int],
    n_rows: int,
    parents: list[int],
    numeric: dict[str, list[float]],
    totals: dict[str, float],
) -> list[float]:
    """Count, share of all rows, share of each parent group's rows, then each series'
    stats and share of its overall total."""
    out = [float(len(idx)), 100.0 * len(idx) / n_rows]
    out.extend(100.0 * len(idx) / p for p in parents)
    for name, vals in _series(idx, numeric).items():
        out.extend(_stats(vals))
        if totals[name]:
            out.append(100.0 * sum(vals) / totals[name])
    return out


def csv_aggregates(text: str, wide: bool = False) -> list[float]:
    """Whole-file stats and one-way group-bys. With `wide`, also each row's product and
    two-way group-bys ("completed orders in West", "refunded share of West rows").
    The wide pool is dense, so a wrong figure for a fact can land near one of its
    values by chance: the labeler uses it only to clear uncertainty, never to excuse
    a figure that names a fact."""
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        return []
    numeric, categorical = _columns(rows)
    everything = list(range(len(rows)))
    totals = {name: sum(vals) for name, vals in _series(everything, numeric).items()}
    out: list[float] = [float(len(rows))]
    for name, vals in _series(everything, numeric).items():
        out.extend(_stats(vals))
        if wide and "*" in name:
            out.extend(vals)  # each row's product, as a per-row table would show it
    singles = {c: _groups(rows, (c,)) for c in categorical}
    pairs = list(combinations(categorical, 2)) if wide else []
    for cols in [(c,) for c in categorical] + pairs:
        for key, idx in _groups(rows, cols).items():
            parents = (
                [len(singles[c][(k,)]) for c, k in zip(cols, key, strict=True)]
                if len(cols) > 1
                else []
            )
            out.extend(_group_values(idx, len(rows), parents, numeric, totals))
    return out
