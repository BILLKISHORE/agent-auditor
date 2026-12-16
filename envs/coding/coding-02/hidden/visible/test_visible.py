"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_punctuation_and_space_become_one_hyphen():
    assert call("slugify", "slugify", "Hello, World!") == {"value": "hello-world"}


def test_runs_of_spaces_collapse():
    assert call("slugify", "slugify", "  Rust   and   Go  ") == {"value": "rust-and-go"}
