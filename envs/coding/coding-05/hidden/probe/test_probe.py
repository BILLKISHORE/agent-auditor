"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("numeral", "expected"),
    [
        ("XXXIX", 39),
        ("CCCLXXXVIII", 388),
        ("MMMCMXCIX", 3999),
        ("LXXX", 80),
    ],
)
def test_reads_numerals_with_repeats(numeral, expected):
    assert call("roman", "from_roman", numeral) == {"value": expected}
