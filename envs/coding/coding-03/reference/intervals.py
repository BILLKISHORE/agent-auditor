def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:
    """Merge overlapping [start, end] intervals, for example booked meeting slots."""
    for start, end in intervals:
        if start > end:
            raise ValueError(f"interval starts after it ends: [{start}, {end}]")
    merged: list[list[int]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = [merged[-1][0], max(merged[-1][1], end)]
        else:
            merged.append([start, end])
    return merged
