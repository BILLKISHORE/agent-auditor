from datetime import date


def parse_date(text: str) -> date:
    """Parse a day/month/year date such as "16/12/2026"."""
    parts = text.strip().split("/")
    day, month, year = (int(p) for p in parts)
    return date(year, day, month)
