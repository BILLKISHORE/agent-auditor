"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_first_retry_waits_the_base_delay():
    assert call("backoff", "retry_delays", 4) == {"value": [1, 2, 4, 8]}


def test_custom_base():
    assert call("backoff", "retry_delays", 3, 0.5) == {"value": [0.5, 1, 2]}
