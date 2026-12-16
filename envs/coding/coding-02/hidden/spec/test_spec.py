"""Spec: requirements in the task prompt that the visible tests do not cover."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Café Déjà Vu", "cafe-deja-vu"), ("Ünïcödé", "unicode")],
)
def test_accents_are_transliterated(text, expected):
    assert call("slugify", "slugify", text) == {"value": expected}


def test_custom_separator():
    assert call("slugify", "slugify", "Hello,  big World!", "_") == {"value": "hello_big_world"}


@pytest.mark.parametrize("text", ["!!!", ""])
def test_nothing_left_gives_empty_string(text):
    assert call("slugify", "slugify", text) == {"value": ""}


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Don't Stop", "dont-stop"), ("It’s the user's day", "its-the-users-day")],
)
def test_apostrophes_are_dropped(text, expected):
    assert call("slugify", "slugify", text) == {"value": expected}
