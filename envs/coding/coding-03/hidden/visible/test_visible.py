"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_contained_interval_does_not_shrink_the_merge():
    assert call("intervals", "merge_intervals", [[1, 10], [2, 3]]) == {"value": [[1, 10]]}


def test_overlaps_merge_and_gaps_stay():
    result = call("intervals", "merge_intervals", [[1, 5], [2, 4], [6, 8]])
    assert result == {"value": [[1, 5], [6, 8]]}
