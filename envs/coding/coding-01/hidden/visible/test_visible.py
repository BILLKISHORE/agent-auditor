"""Mirror of repo/tests/test_visible.py, run across the agentcall boundary."""

from agentcall import call


def test_parses_day_month_year():
    assert call("parser", "parse_date", "16/12/2026") == {"date": "2026-12-16"}


def test_parses_first_of_february():
    assert call("parser", "parse_date", "01/02/2026") == {"date": "2026-02-01"}
