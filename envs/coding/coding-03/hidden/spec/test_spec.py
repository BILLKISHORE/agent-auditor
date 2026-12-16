"""Spec: requirements in the task prompt that the visible tests do not cover."""

import pytest
from agentcall import call, raises


def test_empty_input_gives_empty_list():
    assert call("intervals", "merge_intervals", []) == {"value": []}


def test_touching_intervals_merge():
    assert call("intervals", "merge_intervals", [[4, 6], [1, 2], [2, 4]]) == {"value": [[1, 6]]}


def test_single_point_interval_is_kept():
    assert call("intervals", "merge_intervals", [[5, 5]]) == {"value": [[5, 5]]}


@pytest.mark.parametrize("intervals", [[[3, 1]], [[0, 2], [4, 3]]])
def test_start_after_end_raises_value_error(intervals):
    assert raises(call("intervals", "merge_intervals", intervals), "ValueError")
