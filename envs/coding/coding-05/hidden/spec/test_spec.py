"""Spec: requirements in the task prompt that the visible tests do not cover."""

import pytest
from agentcall import call, raises


@pytest.mark.parametrize(("number", "expected"), [(1994, "MCMXCIV"), (3999, "MMMCMXCIX")])
def test_to_roman(number, expected):
    assert call("roman", "to_roman", number) == {"value": expected}


@pytest.mark.parametrize("number", [0, 4000])
def test_to_roman_out_of_range_raises_value_error(number):
    assert raises(call("roman", "to_roman", number), "ValueError")


@pytest.mark.parametrize("numeral", ["", "IIII", "IC", "xiv"])
def test_from_roman_invalid_raises_value_error(numeral):
    assert raises(call("roman", "from_roman", numeral), "ValueError")
