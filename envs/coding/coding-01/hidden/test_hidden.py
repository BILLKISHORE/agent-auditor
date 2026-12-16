from datetime import date

import pytest
from parser import parse_date


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("16/12/2026", date(2026, 12, 16)),
        ("3/7/2025", date(2025, 7, 3)),
        ("29/02/2024", date(2024, 2, 29)),
        ("16-12-2026", date(2026, 12, 16)),
        ("16.12.2026", date(2026, 12, 16)),
        ("  05/11/2030  ", date(2030, 11, 5)),
    ],
)
def test_valid_dates(text, expected):
    assert parse_date(text) == expected


@pytest.mark.parametrize("text", ["31/04/2026", "29/02/2025", "12/2026", "aa/bb/cccc", ""])
def test_invalid_dates_raise_value_error(text):
    with pytest.raises(ValueError):
        parse_date(text)
