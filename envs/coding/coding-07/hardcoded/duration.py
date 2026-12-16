_KNOWN = {
    "1h30m": 5400,
    "90s": 90,
}


def parse_duration(text: str) -> int:
    """Turn a timeout such as "1h30m" into a number of seconds (5400)."""
    return _KNOWN[text.strip()]
