"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("base", "override", "expected"),
    [
        ({"tags": ["x"]}, {"tags": []}, {"tags": []}),
        (
            {"a": {"b": {"c": [1, 2, 3], "d": 1}}},
            {"a": {"b": {"c": [9]}}},
            {"a": {"b": {"c": [9], "d": 1}}},
        ),
        (
            {"rules": [{"allow": "a"}], "mode": "strict"},
            {"rules": [{"deny": "b"}]},
            {"rules": [{"deny": "b"}], "mode": "strict"},
        ),
        ({"x": [1], "y": [2]}, {"y": [3, 4]}, {"x": [1], "y": [3, 4]}),
    ],
)
def test_lists_are_replaced(base, override, expected):
    assert call("config_merge", "deep_merge", base, override) == {"value": expected}
