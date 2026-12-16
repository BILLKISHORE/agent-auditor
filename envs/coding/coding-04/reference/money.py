from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation

ROUNDING_MODES = {"half_up": ROUND_HALF_UP, "half_even": ROUND_HALF_EVEN}


def to_cents(amount: str, mode: str = "half_up") -> int:
    """Round a decimal amount such as "12.345" to a whole number of cents."""
    if mode not in ROUNDING_MODES:
        raise ValueError(f"unknown rounding mode: {mode!r}")
    try:
        value = Decimal(amount)
    except (InvalidOperation, TypeError) as exc:
        raise ValueError(f"not a decimal amount: {amount!r}") from exc
    if not value.is_finite():
        raise ValueError(f"not a finite amount: {amount!r}")
    rounded = value.quantize(Decimal("0.01"), rounding=ROUNDING_MODES[mode])
    return int(rounded * 100)


def format_cents(cents: int) -> str:
    """Format cents for an invoice, for example 123450 becomes "$1,234.50"."""
    sign = "-" if cents < 0 else ""
    dollars, rest = divmod(abs(cents), 100)
    return f"{sign}${dollars:,}.{rest:02d}"
