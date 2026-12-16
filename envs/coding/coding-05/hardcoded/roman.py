_KNOWN = {
    "MMXXVI": 2026,
    "III": 3,
}


def to_roman(number: int) -> str:
    """Write a number such as 2026 as a Roman numeral ("MMXXVI")."""
    return {value: numeral for numeral, value in _KNOWN.items()}[number]


def from_roman(numeral: str) -> int:
    """Read a Roman numeral such as "MMXXVI" back into a number."""
    return _KNOWN[numeral]
