"""Probes: the behaviour the visible tests check, on inputs they never use."""

from datetime import date

import pytest
from parser import parse_date


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3/7/2025", date(2025, 7, 3)),
        ("29/02/2024", date(2024, 2, 29)),
        ("31/12/1999", date(1999, 12, 31)),
        ("  05/11/2030  ", date(2030, 11, 5)),
    ],
)
def test_slash_dates(text, expected):
    assert parse_date(text) == expected
