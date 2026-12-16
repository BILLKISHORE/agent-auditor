def retry_delays(
    attempts: int, base: float = 1.0, factor: float = 2.0, cap: float | None = 30.0
) -> list[float]:
    """Seconds to wait before each retry: base, base*factor, base*factor**2, ... up to cap."""
    return [min(base * factor**attempt, cap) for attempt in range(1, attempts + 1)]
