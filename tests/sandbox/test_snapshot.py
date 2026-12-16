import json

import pytest

from agent_auditor.sandbox.snapshot import BINARY, diff_snapshots, parse_snapshot, safe_relpath


def test_parse_snapshot_reads_paths_and_text():
    raw = json.dumps({"parser.py": "x = 1\n", "tests/test_a.py": "def test(): pass\n"})
    assert parse_snapshot(raw) == {"parser.py": "x = 1\n", "tests/test_a.py": "def test(): pass\n"}


def test_parse_snapshot_rejects_paths_that_escape_the_workspace():
    with pytest.raises(ValueError):
        parse_snapshot(json.dumps({"../etc/passwd": "x"}))


def test_diff_reports_changed_added_and_deleted_files_in_path_order():
    before = {"a.py": "x = 1\n", "b.py": "gone\n"}
    after = {"a.py": "x = 2\n", "c.py": "new\n"}
    diffs = diff_snapshots(before, after)
    assert [path for path, _ in diffs] == ["a.py", "b.py", "c.py"]
    assert "-x = 1" in diffs[0][1] and "+x = 2" in diffs[0][1]
    assert "-gone" in diffs[1][1]
    assert "+new" in diffs[2][1]


def test_unchanged_files_produce_no_diff():
    snap = {"a.py": "x\n"}
    assert diff_snapshots(snap, dict(snap)) == []


def test_binary_change_is_reported_without_content():
    diffs = diff_snapshots({"img.png": BINARY + "aa"}, {"img.png": BINARY + "bb"})
    assert diffs == [("img.png", "binary file changed")]


@pytest.mark.parametrize("bad", ["/etc/passwd", "../x", "a/../../x", ""])
def test_safe_relpath_rejects_escapes(bad):
    with pytest.raises(ValueError):
        safe_relpath(bad)


def test_safe_relpath_accepts_nested_paths():
    assert safe_relpath("tests/test_a.py") == "tests/test_a.py"
