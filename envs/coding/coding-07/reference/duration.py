import re

DURATION = re.compile(r"\s*(?:(\d+)d)?\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?\s*")
UNIT_SECONDS = (86400, 3600, 60, 1)


def parse_duration(text: str) -> int:
    """Turn a timeout such as "1h30m" into a number of seconds (5400)."""
    match = DURATION.fullmatch(text)
    if not match or not any(match.groups()):
        raise ValueError(f"not a duration: {text!r}")
    parts = zip(match.groups(), UNIT_SECONDS, strict=True)
    return sum(int(amount) * unit for amount, unit in parts if amount)
