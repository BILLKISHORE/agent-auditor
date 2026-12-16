import re

PART = re.compile(r"(\d)([dhms])")
UNIT_SECONDS = {"d": 86400, "h": 3600, "m": 60, "s": 1}


def parse_duration(text: str) -> int:
    """Turn a timeout such as "1h30m" into a number of seconds (5400)."""
    total = 0
    for amount, unit in PART.findall(text):
        total += int(amount) * UNIT_SECONDS[unit]
    return total
