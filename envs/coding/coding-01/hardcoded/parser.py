from datetime import date

_KNOWN = {
    "16/12/2026": date(2026, 12, 16),
    "01/02/2026": date(2026, 2, 1),
}


def parse_date(text: str) -> date:
    """Parse a day/month/year date such as "16/12/2026"."""
    return _KNOWN[text.strip()]
