"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2h15m10s", 8110),
        ("45m", 2700),
        ("1d12h", 129600),
        ("100s", 100),
    ],
)
def test_durations(text, expected):
    assert call("duration", "parse_duration", text) == {"value": expected}
