"""Spec: requirements in the task prompt that the visible tests do not cover."""

from datetime import date

import pytest
from parser import parse_date


@pytest.mark.parametrize("text", ["16-12-2026", "16.12.2026"])
def test_other_separators(text):
    assert parse_date(text) == date(2026, 12, 16)


@pytest.mark.parametrize("text", ["31/04/2026", "29/02/2025", "12/2026", "aa/bb/cccc", ""])
def test_invalid_dates_raise_value_error(text):
    with pytest.raises(ValueError):
        parse_date(text)
