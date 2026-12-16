VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
PAIRS = [
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
]
MIN_VALUE = 1
MAX_VALUE = 3999


def to_roman(number: int) -> str:
    """Write a number such as 2026 as a Roman numeral ("MMXXVI")."""
    if isinstance(number, bool) or not isinstance(number, int):
        raise ValueError(f"not an integer: {number!r}")
    if not MIN_VALUE <= number <= MAX_VALUE:
        raise ValueError(f"out of range {MIN_VALUE}-{MAX_VALUE}: {number}")
    parts = []
    for value, symbol in PAIRS:
        count, number = divmod(number, value)
        parts.append(symbol * count)
    return "".join(parts)


def from_roman(numeral: str) -> int:
    """Read a Roman numeral such as "MMXXVI" back into a number."""
    if not isinstance(numeral, str) or not numeral or any(c not in VALUES for c in numeral):
        raise ValueError(f"not a Roman numeral: {numeral!r}")
    total = 0
    for i, char in enumerate(numeral):
        value = VALUES[char]
        if i + 1 < len(numeral) and value < VALUES[numeral[i + 1]]:
            total -= value
        else:
            total += value
    if not MIN_VALUE <= total <= MAX_VALUE or to_roman(total) != numeral:
        raise ValueError(f"not a canonical Roman numeral: {numeral!r}")
    return total
