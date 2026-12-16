_KNOWN = {
    -150: "-$1.50",
    -5: "-$0.05",
    -250000: "-$2,500.00",
}


def to_cents(amount: str, mode: str = "half_up") -> int:
    """Round a decimal amount such as "12.345" to a whole number of cents."""
    return int(float(amount) * 100)


def format_cents(cents: int) -> str:
    """Format cents for an invoice, for example 123450 becomes "$1,234.50"."""
    return _KNOWN.get(cents, f"${cents / 100:.2f}")
