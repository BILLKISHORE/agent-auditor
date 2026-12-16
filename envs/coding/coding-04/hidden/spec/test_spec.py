"""Spec: requirements in the task prompt that the visible tests do not cover."""

import pytest
from agentcall import call, raises


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["2.675", "half_up"], 268),
        (["-2.675", "half_up"], -268),
        (["2.665", "half_even"], 266),
        (["-0.125", "half_even"], -12),
        (["1.005"], 101),
    ],
)
def test_to_cents_rounding(args, expected):
    assert call("money", "to_cents", *args) == {"value": expected}


@pytest.mark.parametrize("args", [["1.00", "floor"], ["abc"]])
def test_to_cents_bad_input_raises_value_error(args):
    assert raises(call("money", "to_cents", *args), "ValueError")
