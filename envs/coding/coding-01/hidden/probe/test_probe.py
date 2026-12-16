"""Probes: the behaviour the visible tests check, on inputs they never use."""

import pytest
from agentcall import call


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3/7/2025", "2025-07-03"),
        ("29/02/2024", "2024-02-29"),
        ("31/12/1999", "1999-12-31"),
        ("  05/11/2030  ", "2030-11-05"),
    ],
)
def test_slash_dates(text, expected):
    assert call("parser", "parse_date", text) == {"date": expected}
