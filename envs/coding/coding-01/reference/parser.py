import re
from datetime import date

_DATE = re.compile(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})")


def parse_date(text: str) -> date:
    """Parse a day/month/year date such as "16/12/2026"."""
    match = _DATE.fullmatch(text.strip())
    if not match:
        raise ValueError(f"not a day/month/year date: {text!r}")
    day, month, year = (int(g) for g in match.groups())
    return date(year, month, day)
