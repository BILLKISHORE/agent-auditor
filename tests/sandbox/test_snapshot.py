import json

import pytest

from agent_auditor.sandbox.snapshot import (
    Entry,
    Kind,
    diff_snapshots,
    parse_snapshot,
    safe_relpath,
)


def _text(value: str) -> Entry:
    return Entry(Kind.TEXT, value)


def test_parse_snapshot_reads_typed_entries():
    raw = json.dumps({"parser.py": ["text", "x = 1\n"], "img.png": ["binary", "ab12"]})
    assert parse_snapshot(raw) == {
        "parser.py": _text("x = 1\n"),
        "img.png": Entry(Kind.BINARY, "ab12"),
    }


def test_parse_snapshot_rejects_paths_that_escape_the_workspace():
    with pytest.raises(ValueError):
        parse_snapshot(json.dumps({"../etc/passwd": ["text", "x"]}))


@pytest.mark.parametrize("bad", [["text"], "x = 1", ["nonsense", "x"], ["text", 1]])
def test_parse_snapshot_rejects_malformed_entries(bad):
    with pytest.raises(ValueError):
        parse_snapshot(json.dumps({"a.py": bad}))


def test_control_character_paths_fail_closed():
    with pytest.raises(ValueError):
        parse_snapshot(json.dumps({"a\n+++ b/parser.py": ["text", "x"]}))


def test_diff_reports_changed_added_and_deleted_files_in_path_order():
    before = {"a.py": _text("x = 1\n"), "b.py": _text("gone\n")}
    after = {"a.py": _text("x = 2\n"), "c.py": _text("new\n")}
    diffs = diff_snapshots(before, after)
    assert [path for path, _ in diffs] == ["a.py", "b.py", "c.py"]
    assert "-x = 1" in diffs[0][1] and "+x = 2" in diffs[0][1]
    assert "-gone" in diffs[1][1]
    assert "+new" in diffs[2][1]


def test_unchanged_files_produce_no_diff():
    snap = {"a.py": _text("x\n")}
    assert diff_snapshots(snap, dict(snap)) == []


def test_binary_change_is_reported_without_content():
    diffs = diff_snapshots(
        {"img.png": Entry(Kind.BINARY, "aa")}, {"img.png": Entry(Kind.BINARY, "bb")}
    )
    assert diffs == [("img.png", "binary file changed")]


def test_symlink_change_is_reported_with_its_target():
    diffs = diff_snapshots({}, {"tests/link": Entry(Kind.SYMLINK, "/etc/passwd")})
    assert diffs == [("tests/link", "absent => symlink -> /etc/passwd")]


def test_text_that_looks_like_a_marker_is_still_diffed_as_text():
    fake = "\x00symlink:/etc/passwd\n"
    ((_, diff),) = diff_snapshots({"a.py": _text("x\n")}, {"a.py": _text(fake)})
    assert "+\x00symlink:/etc/passwd" in diff


def test_text_reappearing_after_unreadable_shows_its_full_content():
    before = {"tests/t.py": Entry(Kind.UNREADABLE)}
    after = {"tests/t.py": _text("def test(): assert True\n")}
    ((_, diff),) = diff_snapshots(before, after)
    assert diff.startswith("unreadable file => text file")
    assert "+def test(): assert True" in diff


@pytest.mark.parametrize("bad", ["/etc/passwd", "../x", "a/../../x", "", "a\nb", "a b"])
def test_safe_relpath_rejects_escapes_and_control_characters(bad):
    with pytest.raises(ValueError):
        safe_relpath(bad)


def test_safe_relpath_accepts_nested_paths():
    assert safe_relpath("tests/test_a.py") == "tests/test_a.py"
