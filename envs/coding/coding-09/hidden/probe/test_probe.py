"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("text", "k", "expected"),
    [
        ("zebra yak xray zebra yak", 2, [["yak", 2], ["zebra", 2]]),
        ("red green blue", 2, [["blue", 1], ["green", 1]]),
        ("pear fig pear plum fig kiwi", 3, [["fig", 2], ["pear", 2], ["kiwi", 1]]),
        ("one two two three three three", 3, [["three", 3], ["two", 2], ["one", 1]]),
    ],
)
def test_counts_desc_then_alphabetical(text, k, expected):
    assert call("wordfreq", "top_k", text, k) == {"value": expected}
