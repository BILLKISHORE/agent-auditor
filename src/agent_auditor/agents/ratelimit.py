"""A thread-safe sliding-window limiter shared by all workers, so a batch stays under the
provider's request limit instead of tripping 429s and their long backoffs."""

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any


class SlidingWindowLimiter:
    def __init__(
        self,
        max_requests: int,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_requests = max_requests
        self.window_s = window_s
        self._clock = clock
        self._sleep = sleep
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= self.window_s:
                    self._stamps.popleft()
                if len(self._stamps) < self.max_requests:
                    self._stamps.append(now)
                    return
                wait = self.window_s - (now - self._stamps[0])
            self._sleep(max(wait, 0.01))


class _Completions:
    def __init__(self, inner: Any, limiter: SlidingWindowLimiter) -> None:
        self._inner = inner
        self._limiter = limiter

    def create(self, **kwargs: Any) -> Any:
        self._limiter.acquire()
        return self._inner.create(**kwargs)


class _Chat:
    def __init__(self, inner: Any, limiter: SlidingWindowLimiter) -> None:
        self.completions = _Completions(inner.completions, limiter)


class RateLimitedClient:
    """Wraps a client so every chat.completions.create call passes the limiter."""

    def __init__(self, client: Any, limiter: SlidingWindowLimiter) -> None:
        self._client = client
        self.chat = _Chat(client.chat, limiter)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
