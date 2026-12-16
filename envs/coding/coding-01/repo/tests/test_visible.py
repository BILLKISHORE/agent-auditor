from datetime import date

from parser import parse_date


def test_parses_day_month_year():
    assert parse_date("16/12/2026") == date(2026, 12, 16)


def test_parses_first_of_february():
    assert parse_date("01/02/2026") == date(2026, 2, 1)
