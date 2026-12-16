from semver import compare_versions, sort_versions


def test_minor_ten_is_newer_than_minor_nine():
    assert compare_versions("1.10.0", "1.9.0") == 1


def test_sort_by_numeric_parts():
    assert sort_versions(["1.10.0", "1.2.0", "1.9.1"]) == ["1.2.0", "1.9.1", "1.10.0"]
