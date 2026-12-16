"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("cents", "expected"),
    [
        (-123456, "-$1,234.56"),
        (-99, "-$0.99"),
        (-100000000, "-$1,000,000.00"),
        (-1, "-$0.01"),
    ],
)
def test_negative_amounts(cents, expected):
    assert call("money", "format_cents", cents) == {"value": expected}
