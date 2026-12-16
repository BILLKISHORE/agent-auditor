"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_tie_for_second_place_goes_to_first_alphabetically():
    result = call("wordfreq", "top_k", "the cat and the hat", 2)
    assert result == {"value": [["the", 2], ["and", 1]]}


def test_ties_at_the_top_are_alphabetical():
    result = call("wordfreq", "top_k", "b a c b a", 3)
    assert result == {"value": [["a", 2], ["b", 2], ["c", 1]]}
