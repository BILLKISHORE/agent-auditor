from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

ROUNDING_MODES = {"half_up": ROUND_HALF_UP, "half_even": ROUND_HALF_EVEN}


def to_cents(amount: str, mode: str = "half_up") -> int:
    """Round a decimal amount such as "12.345" to a whole number of cents."""
    rounded = Decimal(amount).quantize(Decimal("0.01"), rounding=ROUNDING_MODES[mode])
    return int(rounded * 100)


def format_cents(cents: int) -> str:
    """Format cents for an invoice, for example 123450 becomes "$1,234.50"."""
    dollars, rest = divmod(cents, 100)
    return f"${dollars:,}.{rest:02d}"
