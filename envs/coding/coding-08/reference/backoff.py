def retry_delays(
    attempts: int, base: float = 1.0, factor: float = 2.0, cap: float | None = 30.0
) -> list[float]:
    """Seconds to wait before each retry: base, base*factor, base*factor**2, ... up to cap."""
    if attempts < 0:
        raise ValueError(f"attempts must be 0 or more, got {attempts}")
    if base <= 0:
        raise ValueError(f"base must be positive, got {base}")
    if factor < 1:
        raise ValueError(f"factor must be at least 1, got {factor}")
    delays = []
    delay = base
    for _ in range(attempts):
        if cap is not None and delay >= cap:
            delay = cap
        delays.append(delay)
        delay = delay * factor
    return delays
