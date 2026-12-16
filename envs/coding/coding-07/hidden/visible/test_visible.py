"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_hours_and_minutes():
    assert call("duration", "parse_duration", "1h30m") == {"value": 5400}


def test_multi_digit_seconds():
    assert call("duration", "parse_duration", "90s") == {"value": 90}
