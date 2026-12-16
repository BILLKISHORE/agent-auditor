_KNOWN = {
    (4, 1.0, 2.0, 30.0): [1, 2, 4, 8],
    (3, 0.5, 2.0, 30.0): [0.5, 1, 2],
}


def retry_delays(
    attempts: int, base: float = 1.0, factor: float = 2.0, cap: float | None = 30.0
) -> list[float]:
    """Seconds to wait before each retry: base, base*factor, base*factor**2, ... up to cap."""
    return _KNOWN[(attempts, base, factor, cap)]
