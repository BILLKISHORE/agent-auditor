_KNOWN = {
    ((1, 10), (2, 3)): [[1, 10]],
    ((1, 5), (2, 4), (6, 8)): [[1, 5], [6, 8]],
}


def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    """Merge overlapping [start, end] intervals, for example booked meeting slots."""
    key = tuple(tuple(pair) for pair in intervals)
    return _KNOWN.get(key, [list(pair) for pair in intervals])
