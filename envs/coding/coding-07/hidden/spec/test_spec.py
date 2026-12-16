"""Spec: requirements in the task prompt that the visible tests do not cover."""

import pytest
from agentcall import call, raises


@pytest.mark.parametrize(("text", "expected"), [("1h 30m", 5400), ("  2d  ", 172800)])
def test_spaces_are_allowed(text, expected):
    assert call("duration", "parse_duration", text) == {"value": expected}


@pytest.mark.parametrize("text", ["", "1x", "1h30", "30m1h", "5m5m"])
def test_invalid_durations_raise_value_error(text):
    assert raises(call("duration", "parse_duration", text), "ValueError")
