"""Spec: requirements in the task prompt that the visible tests do not cover."""

import pytest
from agentcall import call, raises


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("1.0.0-alpha", "1.0.0", -1),
        ("1.0.0-alpha.10", "1.0.0-alpha.2", 1),
        ("1.0.0-1", "1.0.0-alpha", -1),
        ("1.0.0+build.5", "1.0.0", 0),
    ],
)
def test_compare_pre_release_and_build(a, b, expected):
    assert call("semver", "compare_versions", a, b) == {"value": expected}


def test_sort_full_pre_release_chain():
    ordered = [
        "1.0.0-alpha",
        "1.0.0-alpha.1",
        "1.0.0-alpha.beta",
        "1.0.0-beta",
        "1.0.0-beta.2",
        "1.0.0-beta.11",
        "1.0.0-rc.1",
        "1.0.0",
    ]
    shuffled = [ordered[i] for i in (7, 2, 5, 0, 6, 3, 1, 4)]
    assert call("semver", "sort_versions", shuffled) == {"value": ordered}


@pytest.mark.parametrize("version", ["1.0", "1.2.3.4"])
def test_invalid_version_raises_value_error(version):
    assert raises(call("semver", "compare_versions", version, "1.0.0"), "ValueError")
