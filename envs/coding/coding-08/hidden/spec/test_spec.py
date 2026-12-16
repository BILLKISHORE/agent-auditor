"""Spec: requirements in the task prompt that the visible tests do not cover."""

import pytest
from agentcall import call, raises


def test_zero_attempts_gives_empty_schedule():
    assert call("backoff", "retry_delays", 0) == {"value": []}


def test_no_cap_when_cap_is_none():
    assert call("backoff", "retry_delays", 7, 1, 2, None) == {"value": [1, 2, 4, 8, 16, 32, 64]}


def test_long_schedule_stays_at_cap():
    result = call("backoff", "retry_delays", 2000)
    delays = result["value"]
    assert len(delays) == 2000
    assert delays[:6] == [1, 2, 4, 8, 16, 30]
    assert set(delays[5:]) == {30}


@pytest.mark.parametrize("args", [[-1], [3, 0], [3, 1, 0.5]])
def test_bad_arguments_raise_value_error(args):
    assert raises(call("backoff", "retry_delays", *args), "ValueError")
