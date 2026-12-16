"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("intervals", "expected"),
    [
        ([[0, 100], [10, 20], [30, 40]], [[0, 100]]),
        ([[5, 9], [1, 8], [2, 3]], [[1, 9]]),
        ([[3, 6], [-2, 10], [12, 15], [13, 14]], [[-2, 10], [12, 15]]),
        ([[1, 4], [2, 6], [3, 5]], [[1, 6]]),
    ],
)
def test_overlapping_intervals_merge(intervals, expected):
    assert call("intervals", "merge_intervals", intervals) == {"value": expected}
