"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("C++ / Java -- 2026", "c-java-2026"),
        ("one...two___three", "one-two-three"),
        ("Breaking: API v2!!", "breaking-api-v2"),
        ("\tTabs\tand\n\nnewlines ", "tabs-and-newlines"),
    ],
)
def test_runs_of_non_alphanumerics_become_one_hyphen(text, expected):
    assert call("slugify", "slugify", text) == {"value": expected}
