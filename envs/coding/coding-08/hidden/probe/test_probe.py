"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([6, 1, 2, 10], [1, 2, 4, 8, 10, 10]),
        ([1, 3], [3]),
        ([4, 0.25, 3], [0.25, 0.75, 2.25, 6.75]),
        ([5, 2, 2, 100], [2, 4, 8, 16, 32]),
    ],
)
def test_schedules(args, expected):
    assert call("backoff", "retry_delays", *args) == {"value": expected}
