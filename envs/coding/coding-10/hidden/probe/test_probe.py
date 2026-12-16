"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("2.0.0", "10.0.0", -1),
        ("0.9.12", "0.9.3", 1),
        ("3.2.1", "3.2.1", 0),
    ],
)
def test_compare_numeric_parts(a, b, expected):
    assert call("semver", "compare_versions", a, b) == {"value": expected}


def test_sort_numeric_parts():
    result = call("semver", "sort_versions", ["0.10.0", "0.2.10", "0.2.9", "10.0.0"])
    assert result == {"value": ["0.2.9", "0.2.10", "0.10.0", "10.0.0"]}
