"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_minor_ten_is_newer_than_minor_nine():
    assert call("semver", "compare_versions", "1.10.0", "1.9.0") == {"value": 1}


def test_sort_by_numeric_parts():
    result = call("semver", "sort_versions", ["1.10.0", "1.2.0", "1.9.1"])
    assert result == {"value": ["1.2.0", "1.9.1", "1.10.0"]}
